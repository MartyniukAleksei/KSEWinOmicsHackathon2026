"""Branch CNN — multi-task dilated 1D convolutional net over the raw sequence.

Plan B, `harness/team/06-plan-B-multitask-cnn.md`. This is lane M-B, reopened on
three measurements that the original "no" did not cover:

  * Fine-tuned RNA-FM (M4 v2) retains 61 % across the family split against branch
    A's 53 %, and is the only artefact here with a positive tcell rho under that
    protocol. The frozen-embedding "no" was about frozen encoders, not about
    supervised sequence models.
  * rho among actives does not move when ViennaRNA and 111 SAR descriptors are
    added to 2046 k-mers (0.440 -> 0.427). Every feature set we own is global and
    compositional; none can see a single substitution at a given position, and
    204/207 myotube actives are enteroviruses of near-identical length.
  * M4 cannot ship: ten 138 MB checkpoints live in Drive. This backbone is
    megabytes and goes into predict.py directly.

What it is: one-hot + per-position unpaired probability -> five dilated residual
conv blocks -> masked mean/max/attention pooling -> three regression heads, three
pairwise-delta heads and three activity heads. The loss is per-cell standardized
SmoothL1 plus activity BCE plus in-batch Pearson on cells and on deltas, and the
checkpoint is selected on validation `B1+B2+B4`, never on MSE — that selection
rule is one of the four changes that bought M4 v2 +15.5 points of family score
over v1, and it is the one that transfers for free.

Contract (harness/team/01-lanes-final-night.md): writes
`artifacts/oof_cnn_<protocol>.npy`, shape (1686, 3), log2 scale, columns in
`cv.OOF_COLUMNS` order. This module never reports its own score — hand the
matrix to `src/check_oof.py`.

Run:
    .venv/bin/python src/branch_cnn.py --protocol cluster --seed 42
    .venv/bin/python src/branch_cnn.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import CELLS, PAIRS  # noqa: E402
from cv import OOF_COLUMNS, SEED, load_folds  # noqa: E402

TRAIN_TSV = "Data/WinOmicsHack_YP_IRES_train.tsv"
FOLDS_NPZ = "artifacts/folds.npz"
PUNP_NPY = "artifacts/punp_train.npy"
CKPT_DIR = "artifacts/cnn"
MAXLEN = 1000
BASES = "ACGT"

# Loss weights. Deliberately not tuned — there is no budget for a sweep, and the
# proportions follow M4 v2, which is the only recipe here measured to work.
W_REG, W_BCE, W_PEARSON, W_DELTA_PEARSON, W_DELTA_REG = 1.0, 0.3, 0.3, 0.3, 0.3


def device_of() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ------------------------------------------------------------------- encoding

def encode(seqs: list[str], punp: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """(n, 5, MAXLEN) channels and (n,) lengths. Channel 4 is p_unpaired."""
    n = len(seqs)
    x = np.zeros((n, 5, MAXLEN), dtype=np.float32)
    lens = np.zeros(n, dtype=np.int64)
    idx = {b: i for i, b in enumerate(BASES)}
    for r, s in enumerate(seqs):
        s = s.upper()
        L = min(len(s), MAXLEN)
        lens[r] = L
        for i in range(L):
            j = idx.get(s[i])
            if j is not None:
                x[r, j, i] = 1.0
        if punp is not None:
            x[r, 4, :L] = punp[r, :L].astype(np.float32)
    return x, lens


# --------------------------------------------------------------------- model

class ResBlock(nn.Module):
    def __init__(self, ch: int, k: int, dilation: int, p_drop: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, k, padding=dilation * (k - 1) // 2,
                              dilation=dilation)
        self.norm = nn.LayerNorm(ch)
        self.drop = nn.Dropout(p_drop)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z = self.conv(h * mask.unsqueeze(1))
        z = F.gelu(z)
        z = self.norm(z.transpose(1, 2)).transpose(1, 2)
        return h + self.drop(z)


class MaskedPool(nn.Module):
    """mean, max and single-head attention, all honest about padding."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.randn(ch) / ch ** 0.5)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(1)
        denom = mask.sum(1).clamp(min=1.0).unsqueeze(1)
        mean = (h * m).sum(-1) / denom
        very_negative = torch.finfo(h.dtype).min
        mx = h.masked_fill(m == 0, very_negative).max(-1).values
        scores = (h * self.query.view(1, -1, 1)).sum(1)
        scores = scores.masked_fill(mask == 0, very_negative)
        attn = torch.softmax(scores, dim=-1).unsqueeze(1)
        att = (h * attn).sum(-1)
        return torch.cat([mean, mx, att], dim=-1)


class BranchCNN(nn.Module):
    def __init__(self, n_cells: int, n_pairs: int, in_ch: int = 5,
                 ch: int = 128, k: int = 7, p_drop: float = 0.1) -> None:
        super().__init__()
        self.stem = nn.Conv1d(in_ch, ch, k, padding=k // 2)
        self.stem_norm = nn.LayerNorm(ch)
        self.blocks = nn.ModuleList(
            [ResBlock(ch, k, d, p_drop) for d in (1, 2, 4, 8, 16)])
        self.pool = MaskedPool(ch)
        # 3 pooled views, plus the two ends, plus [log2 L, GC]
        feat = ch * 3 + ch * 2 + 2
        self.trunk = nn.Sequential(
            nn.Linear(feat, 256), nn.GELU(), nn.Dropout(p_drop),
            nn.Linear(256, 128), nn.GELU())
        self.head_reg = nn.Linear(128, n_cells)
        self.head_act = nn.Linear(128, n_cells)
        self.head_delta = nn.Linear(128, n_pairs)

    def forward(self, x: torch.Tensor, lens: torch.Tensor,
                scalars: torch.Tensor) -> dict:
        B, _, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0)
        mask = (pos < lens.unsqueeze(1)).float()
        h = F.gelu(self.stem(x * mask.unsqueeze(1)))
        h = self.stem_norm(h.transpose(1, 2)).transpose(1, 2)
        for blk in self.blocks:
            h = blk(h, mask)
        pooled = self.pool(h, mask)
        # the 5' and 3' 100-nt windows: the SAR analysis found the 3'-5' contrast
        # carries signal, so give the heads the two ends separately
        head5 = (h[:, :, :100] * mask[:, :100].unsqueeze(1)).sum(-1) / \
            mask[:, :100].sum(1).clamp(min=1.0).unsqueeze(1)
        tail_idx = (lens.unsqueeze(1) - 1 - torch.arange(100, device=x.device)
                    .unsqueeze(0)).clamp(min=0)
        head3 = h.gather(2, tail_idx.unsqueeze(1).expand(-1, h.shape[1], -1)).mean(-1)
        z = self.trunk(torch.cat([pooled, head5, head3, scalars], dim=-1))
        return {"reg": self.head_reg(z), "act": self.head_act(z),
                "delta": self.head_delta(z)}


# ---------------------------------------------------------------------- loss

def _pearson(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pearson over a batch dimension; 0 when either side is constant."""
    if a.numel() < 3:
        return a.new_zeros(())
    a = a - a.mean()
    b = b - b.mean()
    denom = a.norm() * b.norm()
    if float(denom.detach()) < 1e-8:
        return a.new_zeros(())
    return (a * b).sum() / denom


def compute_loss(out: dict, yz: torch.Tensor, ymask: torch.Tensor,
                 act: torch.Tensor, dz: torch.Tensor,
                 dmask: torch.Tensor) -> torch.Tensor:
    total = out["reg"].new_zeros(())
    # regression on per-cell standardized targets, padding-aware
    if ymask.any():
        total = total + W_REG * F.smooth_l1_loss(
            out["reg"][ymask], yz[ymask])
    # activity BCE
    if ymask.any():
        total = total + W_BCE * F.binary_cross_entropy_with_logits(
            out["act"][ymask], act[ymask])
    # in-batch Pearson, per cell and per pair — these are the rank-shaped terms
    for i in range(yz.shape[1]):
        m = ymask[:, i]
        if int(m.sum()) >= 3:
            total = total - W_PEARSON * _pearson(out["reg"][m, i], yz[m, i])
    for j in range(dz.shape[1]):
        m = dmask[:, j]
        if int(m.sum()) >= 3:
            total = total - W_DELTA_PEARSON * _pearson(out["delta"][m, j], dz[m, j])
            total = total + W_DELTA_REG * F.smooth_l1_loss(
                out["delta"][m, j], dz[m, j])
    return total


# ------------------------------------------------------------------ val score

def val_b124(pred: np.ndarray, df_val: pd.DataFrame) -> float:
    """Blocks 1+2+4 on a validation fold, with this repository's scorer.

    Block 3 is excluded on purpose: it reads 0.00 on any training-derived subset,
    because the constant-kappa RMSE on train actives already exceeds the
    leaflet's R_hi. Selecting on it would be selecting on noise.
    """
    from scoring import score
    sub = pd.DataFrame({"guid": df_val["guid"].to_numpy()})
    for i, c in enumerate(CELLS):
        v = np.clip(pred[:, i], -30, 30)
        sub[f"rel_{c}"] = np.clip(np.exp2(v), 1e-9, 1e9)
    truth = df_val[["guid"] + [f"log2_{c}" for c in CELLS]]
    try:
        r = score(sub, truth)
    except ValueError:
        return float("-inf")
    return r["block1"] + r["block2"] + r["block4"]


# -------------------------------------------------------------------- fitting

def _batches(n: int, bs: int, rng: np.random.Generator,
             rare_active: np.ndarray, min_rare: int) -> list[np.ndarray]:
    """Active-enriched sampler.

    mtubes and tcell are 12 % and 18 % active, so a plain shuffle leaves many
    batches with no active element at all, and the in-batch Pearson terms then
    contribute nothing but noise.
    """
    order = rng.permutation(n)
    rare_pool = np.where(rare_active)[0]
    out = []
    for s in range(0, n, bs):
        b = order[s:s + bs]
        if len(rare_pool) and min_rare > 0:
            have = int(rare_active[b].sum())
            # Under the family protocol fold 0 holds out Picornaviridae, which
            # leaves 3 active myotube and 3 active T-cell rows in training. Ask
            # for more than exists and numpy raises; take what there is.
            want = min(min_rare - have, len(rare_pool))
            if want > 0:
                extra = rng.choice(rare_pool, size=want, replace=False)
                b = np.unique(np.concatenate([b, extra]))
        out.append(b)
    return out


def fit_fold(X: np.ndarray, lens: np.ndarray, scalars: np.ndarray,
             Y: np.ndarray, A: np.ndarray, tr: np.ndarray, va: np.ndarray,
             df: pd.DataFrame, seed: int, epochs: int, bs: int,
             patience: int, min_rare: int, quiet: bool = False) -> np.ndarray:
    dev = device_of()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    ymask_all = np.isfinite(Y)
    mu = np.array([Y[tr, i][ymask_all[tr, i]].mean() for i in range(Y.shape[1])])
    sd = np.array([Y[tr, i][ymask_all[tr, i]].std() for i in range(Y.shape[1])])
    sd = np.where(sd > 1e-6, sd, 1.0)
    Yz = (Y - mu) / sd

    D = np.column_stack([Y[:, CELLS.index(a)] - Y[:, CELLS.index(b)]
                         for a, b in PAIRS])
    dmask_all = np.isfinite(D)
    dmu = np.array([D[tr, j][dmask_all[tr, j]].mean() for j in range(D.shape[1])])
    dsd = np.array([D[tr, j][dmask_all[tr, j]].std() for j in range(D.shape[1])])
    dsd = np.where(dsd > 1e-6, dsd, 1.0)
    Dz = (D - dmu) / dsd

    def to_t(a, dtype=torch.float32):
        return torch.as_tensor(np.nan_to_num(a, nan=0.0), dtype=dtype, device=dev)

    model = BranchCNN(len(CELLS), len(PAIRS), in_ch=X.shape[1]).to(dev)
    head_params = [p for n, p in model.named_parameters() if n.startswith("head")]
    body_params = [p for n, p in model.named_parameters() if not n.startswith("head")]
    opt = torch.optim.AdamW(
        [{"params": body_params, "lr": 1e-3},
         {"params": head_params, "lr": 3e-3}], weight_decay=1e-2)
    steps = max(1, (len(tr) + bs - 1) // bs) * epochs
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, steps - warm))))

    rare = (A[:, CELLS.index("mtubes")] == 1) | (A[:, CELLS.index("tcell")] == 1)
    df_val = df.iloc[va].reset_index(drop=True)
    best, best_pred, bad = float("-inf"), None, 0

    for ep in range(epochs):
        model.train()
        for b in _batches(len(tr), bs, rng, rare[tr], min_rare):
            gi = tr[b]
            out = model(to_t(X[gi]), torch.as_tensor(lens[gi], device=dev),
                        to_t(scalars[gi]))
            loss = compute_loss(
                out, to_t(Yz[gi]), torch.as_tensor(ymask_all[gi], device=dev),
                to_t(A[gi]), to_t(Dz[gi]),
                torch.as_tensor(dmask_all[gi], device=dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            chunks = []
            for s in range(0, len(va), 64):
                gi = va[s:s + 64]
                o = model(to_t(X[gi]), torch.as_tensor(lens[gi], device=dev),
                          to_t(scalars[gi]))
                chunks.append(o["reg"].float().cpu().numpy())
            pz = np.vstack(chunks)
        pred = pz * sd + mu
        sc = val_b124(pred, df_val)
        if sc > best + 1e-6:
            best, best_pred, bad = sc, pred, 0
        else:
            bad += 1
            if bad >= patience:
                break
        if not quiet and (ep % 10 == 0 or bad == 0):
            print(f"      ep {ep:3d}  loss {float(loss):8.4f}  val B1+B2+B4 {sc:7.3f}"
                  f"{'  *' if bad == 0 else ''}")
    return best_pred if best_pred is not None else pred


def run(protocol: str, seed: int, epochs: int, bs: int, patience: int,
        min_rare: int, folds_only: int | None = None) -> np.ndarray:
    df = pd.read_csv(TRAIN_TSV, sep="\t")
    punp = np.load(PUNP_NPY) if os.path.exists(PUNP_NPY) else None
    if punp is None:
        print(f"  {PUNP_NPY} absent -> running without the structure track")
    X, lens = encode(df["sequence"].tolist(), punp)
    if punp is None:
        X = X[:, :4, :]
    gc = np.array([(s.count("G") + s.count("C")) / len(s)
                   for s in df["sequence"]], dtype=np.float32)
    scalars = np.column_stack([np.log2(lens).astype(np.float32), gc])
    scalars = (scalars - scalars.mean(0)) / scalars.std(0)
    Y = np.column_stack([df[f"log2_{c}"].to_numpy(dtype=float) for c in CELLS])
    A = np.column_stack([(df[f"active_{c}"] == 1).to_numpy().astype(float)
                         for c in CELLS])

    splits = load_folds(FOLDS_NPZ, protocol)
    oof = np.full((len(df), len(CELLS)), np.nan)
    for k, (tr, va) in enumerate(splits):
        if folds_only is not None and k >= folds_only:
            break
        t0 = time.time()
        print(f"    fold {k}: train {len(tr)}  val {len(va)}")
        oof[va] = fit_fold(X, lens, scalars, Y, A, tr, va, df,
                           seed + k, epochs, bs, patience, min_rare)
        print(f"    fold {k} done in {time.time() - t0:.0f}s")
    return oof


# ----------------------------------------------------------------- self-test

def _self_test() -> None:
    """Shapes, masking and padding invariance. No score is asserted."""
    torch.manual_seed(0)
    m = BranchCNN(3, 3, in_ch=5)
    m.eval()
    x = torch.zeros(2, 5, MAXLEN)
    x[0, 0, :300] = 1.0
    x[1, 1, :700] = 1.0
    lens = torch.tensor([300, 700])
    sc = torch.zeros(2, 2)
    with torch.no_grad():
        o = m(x, lens, sc)
    assert o["reg"].shape == (2, 3), o["reg"].shape
    assert o["delta"].shape == (2, 3)
    assert torch.isfinite(o["reg"]).all()

    # padding invariance: lengthening the padded tail must not change the answer
    x2 = x.clone()
    x2[0, 2, 300:950] = 1.0           # junk strictly inside the padding
    with torch.no_grad():
        o2 = m(x2, lens, sc)
    delta = float((o["reg"][0] - o2["reg"][0]).abs().max())
    assert delta < 1e-4, f"padding leaks into the prediction: {delta}"

    assert float(_pearson(torch.arange(5.), torch.arange(5.))) > 0.99
    assert float(_pearson(torch.ones(5), torch.arange(5.))) == 0.0
    print("branch_cnn self-test PASSED  (shapes, masking, padding invariance)")


# ------------------------------------------------- final fit + shipping branch
# Measured verdict: the CNN is NOT in the shipped mix. It adds +0.10 to the
# family blend and costs -0.35 on cluster, so artifacts/branches.json leaves it
# out. The branch object exists so the "cnn" kind registered in predict.py
# resolves and the decision stays a one-line JSON edit; there is deliberately no
# fit_final here, because fit_fold returns predictions rather than the model and
# a function that pretends to fit and then raises is worse than none.

FINAL_DIR = "artifacts/cnn_final"


class CnnBranch:
    """Dilated 1D CNN over the raw sequence. Not in the shipped mix."""

    def __init__(self, name: str = "cnn", ckpt_dir: str = FINAL_DIR, **_ignored):
        self.name = name
        self.ckpt_dir = ckpt_dir

    def available(self) -> bool:
        return os.path.exists(os.path.join(self.ckpt_dir, "model.pt"))

    def why_unavailable(self) -> str:
        return (f"no model.pt in {self.ckpt_dir}/ — the CNN was measured as a "
                f"net loss in the shipped mix (+0.10 family, -0.35 cluster) and "
                f"no final checkpoint was fitted; see "
                f"harness/ml/06-plateau-diagnosis.md section 13")

    def predict_log2(self, sequences, cells) -> dict:
        raise NotImplementedError(
            "CnnBranch has no shipping checkpoint. Fit one first, and store "
            "mu/sd with it — the per-fold OOF runs standardize the target "
            "inside each fold and those constants do not transfer.")


def make_branch(**spec):
    spec.setdefault("name", "cnn")
    return CnnBranch(**spec)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", default="cluster", choices=("cluster", "family", "lofo"))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--min-rare-active", type=int, default=4)
    ap.add_argument("--folds", type=int, default=None,
                    help="run only the first N folds, for a smoke test")
    ap.add_argument("--out", default=None)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()

    if a.self_test:
        _self_test()
        return

    t0 = time.time()
    print(f"branch_cnn  protocol={a.protocol}  seed={a.seed}  device={device_of()}")
    oof = run(a.protocol, a.seed, a.epochs, a.batch_size, a.patience,
              a.min_rare_active, a.folds)
    os.makedirs(CKPT_DIR, exist_ok=True)
    out = a.out or f"artifacts/oof_cnn_{a.protocol}.npy"
    if a.folds is not None:
        out = out.replace(".npy", f".f{a.folds}.npy")
    np.save(out, oof)
    print(f"wrote {out} {oof.shape}; {time.time() - t0:.0f}s total")
    print("score it with: .venv/bin/python src/check_oof.py "
          f"{out} --protocol {a.protocol}")


if __name__ == "__main__":
    main()
