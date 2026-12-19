"""M2: multi-task CNN over raw sequence, shared trunk with mu and delta heads.

The premise of this lane is that branch G proved reweighting cannot raise rho among actives,
and that a representation learning mu (overall strength) and delta (cell-type preference)
*jointly* might. A gradient-boosted model over k-mer counts cannot share anything between the
three cell types; this can.

Design, following the lane brief:

* **Masked global pooling, no padding to a global maximum.** Inserts run 300-1000 nt. Padding
  everything to 1000 would make a third of the T-cell inputs mostly zeros and let the pooling
  statistics track length instead of content. Batches are bucketed by length and padded to the
  batch maximum, and every pooling operation respects the mask.
* **mu plus delta with the sum constrained to zero.** The head predicts one shared scalar and
  three deviations whose mean is subtracted, so `yhat_c = mu + delta_c` reproduces the
  decomposition the scorer actually rewards: block 4 reads the pairwise differences, which are
  exactly `delta_i - delta_j`, while blocks 1 to 3 read the level.
* **Dilated convolutions.** An IRES element is a few hundred nucleotides of structure; a stack
  of dilated kernels reaches that span in a handful of layers without pooling the positions
  away. DeepIRES converged on the same choice.

Honest framing of what this can and cannot be judged on. Under the family-disjoint protocol
four of five folds contain no myotube or T-cell actives at all, so this model's rho for those
two cell types is not measurable there and only its hepatocyte column means anything. Judge it
on hepatocytes under `family` and on everything under `cluster`, and treat the strict myotube
and T-cell figures as undefined rather than as a result.

Writes `artifacts/oof_m2_<protocol>_seed<seed>.npy` in the (1686, 3) contract via cv.save_oof.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from config import CELLS, SEEDS  # noqa: E402
from cv import load_folds, save_oof  # noqa: E402

BASES = {"A": 0, "C": 1, "G": 2, "T": 3}
TRAIN_TSV = "Data/WinOmicsHack_YP_IRES_train.tsv"


def encode(seqs: list[str]) -> list[np.ndarray]:
    """One index per nucleotide; unknown letters are dropped rather than guessed."""
    out = []
    for s in seqs:
        out.append(np.array([BASES[ch] for ch in s if ch in BASES], dtype=np.int64))
    return out


class Trunk(nn.Module):
    """Dilated convolution stack over one-hot sequence."""

    def __init__(self, width: int = 128, depth: int = 5, dropout: float = 0.15):
        super().__init__()
        self.stem = nn.Conv1d(4, width, kernel_size=9, padding=4)
        self.blocks = nn.ModuleList()
        for i in range(depth):
            d = 2 ** i
            self.blocks.append(nn.Sequential(
                nn.BatchNorm1d(width),
                nn.GELU(),
                nn.Conv1d(width, width, kernel_size=5, padding=2 * d, dilation=d),
                nn.Dropout(dropout),
            ))
        self.width = width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = h + blk(h)  # residual, so depth cannot hurt a short sequence
        return h


class M2(nn.Module):
    def __init__(self, n_cells: int, width: int = 128, depth: int = 5, dropout: float = 0.15):
        super().__init__()
        self.trunk = Trunk(width, depth, dropout)
        # Mean and max over the unpadded positions, plus log length.
        feat = 2 * width + 1
        self.head = nn.Sequential(
            nn.LayerNorm(feat), nn.Linear(feat, 128), nn.GELU(), nn.Dropout(dropout))
        self.mu = nn.Linear(128, 1)
        self.delta = nn.Linear(128, n_cells)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)                              # (B, W, L)
        m = mask.unsqueeze(1)                          # (B, 1, L)
        n = m.sum(dim=2).clamp(min=1.0)
        mean = (h * m).sum(dim=2) / n
        very_negative = torch.finfo(h.dtype).min
        mx = h.masked_fill(m == 0, very_negative).amax(dim=2)
        loglen = torch.log(n)
        z = self.head(torch.cat([mean, mx, loglen], dim=1))
        mu = self.mu(z)                                # (B, 1)
        d = self.delta(z)
        d = d - d.mean(dim=1, keepdim=True)            # sum of deviations is zero
        return mu + d                                  # (B, n_cells)


def batches(idx: np.ndarray, lengths: np.ndarray, size: int, shuffle: bool, rng):
    """Length-bucketed batches, so padding stays close to each batch's own maximum."""
    order = idx[np.argsort(lengths[idx], kind="stable")]
    chunks = [order[i:i + size] for i in range(0, len(order), size)]
    if shuffle:
        rng.shuffle(chunks)
    return chunks


def collate(enc: list[np.ndarray], rows: np.ndarray, device):
    lens = [len(enc[i]) for i in rows]
    L = max(lens)
    x = torch.zeros(len(rows), 4, L)
    mask = torch.zeros(len(rows), L)
    for j, i in enumerate(rows):
        e = enc[i]
        x[j, e, np.arange(len(e))] = 1.0
        mask[j, :len(e)] = 1.0
    return x.to(device), mask.to(device)


def masked_mse(pred, target, observed, weights) -> torch.Tensor:
    """Mean squared error over observed entries only, weighted per cell type."""
    err = (pred - target) ** 2 * observed * weights
    denom = (observed * weights).sum().clamp(min=1.0)
    return err.sum() / denom


def run_fold(enc, Y, obs, tr, va, lengths, args, device, seed: int) -> np.ndarray:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = M2(len(CELLS), args.width, args.depth, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = max(1, args.epochs * (len(tr) // args.batch + 1))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)

    # Standardise each cell's observed targets so no column dominates the loss by scale.
    mu_c = np.array([Y[tr, c][obs[tr, c] > 0].mean() for c in range(len(CELLS))])
    sd_c = np.array([Y[tr, c][obs[tr, c] > 0].std() + 1e-8 for c in range(len(CELLS))])
    Yz = (Y - mu_c) / sd_c
    w = torch.tensor(args.cell_weights, dtype=torch.float32, device=device)

    # An inner split for round selection — never the fold being scored.
    inner = rng.permutation(tr)
    cut = int(0.85 * len(inner))
    fit_rows, dev_rows = inner[:cut], inner[cut:]

    best, best_state, patience = float("inf"), None, 0
    for epoch in range(args.epochs):
        model.train()
        for rows in batches(fit_rows, lengths, args.batch, True, rng):
            x, mask = collate(enc, rows, device)
            t = torch.tensor(Yz[rows], dtype=torch.float32, device=device)
            o = torch.tensor(obs[rows], dtype=torch.float32, device=device)
            loss = masked_mse(model(x, mask), t, o, w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        model.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for rows in batches(dev_rows, lengths, args.batch, False, rng):
                x, mask = collate(enc, rows, device)
                t = torch.tensor(Yz[rows], dtype=torch.float32, device=device)
                o = torch.tensor(obs[rows], dtype=torch.float32, device=device)
                tot += masked_mse(model(x, mask), t, o, w).item() * len(rows)
                cnt += len(rows)
        dev = tot / max(cnt, 1)
        if dev < best - 1e-4:
            best, patience = dev, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    pred = np.zeros((len(va), len(CELLS)))
    pos = {r: j for j, r in enumerate(va)}
    with torch.no_grad():
        for rows in batches(va, lengths, args.batch, False, rng):
            x, mask = collate(enc, rows, device)
            p = model(x, mask).cpu().numpy() * sd_c + mu_c
            for j, r in enumerate(rows):
                pred[pos[r]] = p[j]
    return pred


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocols", nargs="+", default=["cluster", "family"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--cell-weights", nargs=3, type=float, default=[1.0, 1.0, 1.0])
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}"
          f"{' — ' + torch.cuda.get_device_name(0) if device == 'cuda' else ''}", flush=True)

    df = pd.read_csv(TRAIN_TSV, sep="\t")
    enc = encode(df.sequence.tolist())
    lengths = np.array([len(e) for e in enc])
    Y = np.column_stack([df[f"log2_{c}"].to_numpy(float) for c in CELLS])
    obs = np.isfinite(Y).astype(float)
    Y = np.nan_to_num(Y, nan=0.0)        # masked out, never read
    print(f"{len(df)} rows, observed per cell: "
          f"{dict(zip(CELLS, obs.sum(axis=0).astype(int)))}", flush=True)

    for protocol in args.protocols:
        splits = load_folds("artifacts/folds.npz", protocol, df.guid.to_numpy())
        for seed in args.seeds:
            t0 = time.time()
            oof = np.full((len(df), len(CELLS)), np.nan)
            for k, (tr, va) in enumerate(splits):
                oof[va] = run_fold(enc, Y, obs, tr, va, lengths, args, device, seed + k)
                print(f"  {protocol} seed {seed} fold {k} done "
                      f"({time.time() - t0:.0f}s)", flush=True)
            if not np.isfinite(oof).all():
                raise ValueError("OOF has rows no fold predicted")
            path = f"artifacts/oof_m2_{protocol}_seed{seed}.npy"
            save_oof(path, {c: oof[:, i] for i, c in enumerate(CELLS)})
            print(f"wrote {path}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
