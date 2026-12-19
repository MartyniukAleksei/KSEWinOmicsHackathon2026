"""Branch CNN-Pre — externally pretrained multi-task dilated 1D-CNN.

Implements Plan C (`harness/team/07-plan-C-external-pretrain.md`):
  - Stage 1 (`work/pretrain/stage1_pretrain.py`) pretrains the exact `BranchCNN`
    backbone from Plan B (`src/branch_cnn.py`) on 42,494 clean, primer-stripped,
    promoter/splicing-filtered, 25-mer-deoverlapped 174-nt bicistronic MPRA oligos
    from Weingarten-Gabbay et al. 2016 (Science, GSE74277).
  - Stage 2 (this module) replaces the external head with dynamic `len(CELLS)`
    regression + `len(CELLS)` activity BCE + `len(PAIRS)` pairwise-delta heads,
    freezes the lower convolutional blocks (`stem`, `stem_norm`, `blocks.0..2`)
    for the first 5 epochs, then unfreezes them at `lr / 10`, with fold-local
    scalar and target standardization and checkpoint selection strictly on
    validation `B1 + B2 + B4`.
  - Saves compact fp16 fold checkpoints locally in `artifacts/cnnpre/` (< 25 MB
    total) and exposes `make_branch(**spec)` for `src/predict.py` (`kind="cnnpre"`).
  - Contract: writes `artifacts/oof_cnnpre_{cluster,family}.npy` of shape
    `(1686, len(CELLS))` in log2 scale. Does NOT report its own OOF score;
    pass matrices to `src/check_oof.py`.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import CELLS, PAIRS  # noqa: E402
from cv import load_folds  # noqa: E402

TRAIN_TSV = "Data/WinOmicsHack_YP_IRES_train.tsv"
FOLDS_NPZ = "artifacts/folds.npz"
PUNP_NPY = "artifacts/punp_train.npy"
PRETRAIN_CKPT = "artifacts/cnnpre/pretrain_backbone.pt"
CKPT_DIR = "artifacts/cnnpre"
DEFAULT_SEEDS = (42, 43, 44)
MAXLEN = 1000
BASES = "ACGT"

W_REG, W_BCE, W_PEARSON, W_DELTA_PEARSON, W_DELTA_REG = 1.0, 0.3, 0.3, 0.3, 0.3


def _punp_worker(seq: str) -> np.ndarray:
    import RNA
    s = seq.upper().replace("T", "U")
    L = len(s)
    fc = RNA.fold_compound(s)
    fc.pf()
    bpp = np.asarray(fc.bpp(), dtype=np.float64)[1:L + 1, 1:L + 1]
    pu = 1.0 - (bpp + bpp.T).sum(axis=1)
    return np.clip(pu, 0.0, 1.0).astype(np.float16)


def compute_punp_padded(sequences: list[str], maxlen: int | None = None,
                        cache_dir: str | None = None, workers: int = 4) -> np.ndarray:
    """Compute per-position ViennaRNA p_unpaired via OS subprocess shards (sandbox-safe)."""
    max_l = maxlen or max((len(s) for s in sequences), default=1)
    sha = hashlib.sha256("\n".join(sequences).encode("utf-8")).hexdigest()[:12]
    cache_path = os.path.join(cache_dir, f"punp_infer_{sha}.npy") if cache_dir else None
    if cache_path and os.path.exists(cache_path):
        arr = np.load(cache_path)
        if arr.shape[0] == len(sequences) and arr.shape[1] >= max_l:
            return arr[:, :max_l]

    n_workers = min(max(1, workers), os.cpu_count() or 1)
    if n_workers > 1 and len(sequences) >= 16:
        with tempfile.TemporaryDirectory() as td:
            idx_splits = np.array_split(np.arange(len(sequences)), n_workers)
            procs, outs = [], []
            for wi, idxs in enumerate(idx_splits):
                if len(idxs) == 0:
                    continue
                in_p = os.path.join(td, f"in_{wi}.txt")
                out_p = os.path.join(td, f"out_{wi}.npy")
                with open(in_p, "w", encoding="ascii") as f:
                    f.write("\n".join(sequences[int(j)] for j in idxs))
                p = subprocess.Popen(
                    [sys.executable, os.path.abspath(__file__), "--punp-shard", in_p, out_p, str(max_l)]
                )
                procs.append(p)
                outs.append(out_p)
            for p in procs:
                if p.wait() != 0:
                    raise RuntimeError("ViennaRNA punp shard failed")
            out = np.vstack([np.load(p) for p in outs])
    else:
        out = np.zeros((len(sequences), max_l), dtype=np.float16)
        for i, s in enumerate(sequences):
            r = _punp_worker(s)
            L = min(len(r), max_l)
            out[i, :L] = r[:L]

    if cache_path:
        os.makedirs(cache_dir, exist_ok=True)
        np.save(cache_path, out)
    return out


def encode_sequences(seqs: list[str], punp: np.ndarray | None,
                     maxlen: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return X (N, C, Lmax), lens (N,), raw_scalars (N, 2) = [log2(L), GC]."""
    n = len(seqs)
    Lmax = maxlen or max(max((len(s) for s in seqs), default=1), 100)
    in_ch = 5 if punp is not None else 4
    x = np.zeros((n, in_ch, Lmax), dtype=np.float32)
    lens = np.zeros(n, dtype=np.int64)
    gc = np.zeros(n, dtype=np.float32)
    idx = {b: i for i, b in enumerate(BASES)}

    for r, s in enumerate(seqs):
        s_up = s.upper()
        true_len = max(len(s_up), 1)
        gc[r] = (s_up.count("G") + s_up.count("C")) / float(true_len)
        L = min(len(s_up), Lmax)
        lens[r] = L
        for i in range(L):
            j = idx.get(s_up[i])
            if j is not None:
                x[r, j, i] = 1.0
        if punp is not None:
            Lp = min(L, punp.shape[1])
            x[r, 4, :Lp] = punp[r, :Lp].astype(np.float32)

    raw_scalars = np.column_stack([np.log2(np.maximum(lens, 1)).astype(np.float32), gc])
    return x, lens, raw_scalars


# ----------------------------------------------------------------- fast loss

def _masked_pearson(pred, target, mask):
    import torch
    m = mask.float()
    cnt = m.sum()
    denom_cnt = cnt.clamp(min=1.0)
    mu_p = (pred * m).sum() / denom_cnt
    mu_t = (target * m).sum() / denom_cnt
    dp = (pred - mu_p) * m
    dt = (target - mu_t) * m
    denom = (dp.pow(2).sum().sqrt() * dt.pow(2).sum().sqrt()).clamp(min=1e-8)
    r = (dp * dt).sum() / denom
    return torch.where(cnt >= 3.0, r, pred.new_zeros(()))


def _compute_loss_fast(out: dict, yz, ymask, act, dz, dmask):
    import torch
    import torch.nn.functional as F

    reg = out["reg"]
    act_logits = out["act"]
    delta = out["delta"]

    ym_f = ymask.float()
    ym_cnt = ym_f.sum().clamp(min=1.0)
    loss_reg = (F.smooth_l1_loss(reg, yz, reduction="none") * ym_f).sum() / ym_cnt
    loss_bce = (F.binary_cross_entropy_with_logits(act_logits, act, reduction="none") * ym_f).sum() / ym_cnt
    total = W_REG * loss_reg + W_BCE * loss_bce

    for i in range(yz.shape[1]):
        total = total - W_PEARSON * _masked_pearson(reg[:, i], yz[:, i], ymask[:, i])

    for j in range(dz.shape[1]):
        mj = dmask[:, j]
        mj_f = mj.float()
        mj_cnt = mj_f.sum().clamp(min=1.0)
        d_l1 = (F.smooth_l1_loss(delta[:, j], dz[:, j], reduction="none") * mj_f).sum() / mj_cnt
        total = total + W_DELTA_REG * torch.where(mj.sum() >= 3, d_l1, reg.new_zeros(()))
        total = total - W_DELTA_PEARSON * _masked_pearson(delta[:, j], dz[:, j], mj)

    return total


def _val_b124(pred: np.ndarray, df_val: pd.DataFrame, cells: tuple[str, ...]) -> float:
    from scoring import score
    sub = pd.DataFrame({"guid": df_val["guid"].to_numpy()})
    for i, c in enumerate(cells):
        v = np.clip(pred[:, i], -30.0, 30.0)
        sub[f"rel_{c}"] = np.clip(np.exp2(v), 1e-9, 1e9)
    truth = df_val[["guid"] + [f"log2_{c}" for c in cells]]
    try:
        r = score(sub, truth)
    except ValueError:
        return float("-inf")
    return float(r["block1"] + r["block2"] + r["block4"])


def _batches(n: int, bs: int, rng: np.random.Generator,
             rare_active: np.ndarray, min_rare: int) -> list[np.ndarray]:
    order = rng.permutation(n)
    rare_pool = np.where(rare_active)[0]
    out = []
    for s in range(0, n, bs):
        b = order[s:s + bs]
        if len(rare_pool) and min_rare > 0:
            have = int(rare_active[b].sum())
            want = min(max(0, min_rare - have), len(rare_pool))
            if want > 0:
                extra = rng.choice(rare_pool, size=want, replace=False)
                b = np.unique(np.concatenate([b, extra]))
        out.append(b)
    return out


def _set_lower_frozen(model, frozen: bool) -> None:
    """Freeze/unfreeze stem + first 3 dilated blocks (`d = 1, 2, 4`), Plan C §3."""
    lower_prefixes = ("stem.", "stem_norm.", "blocks.0.", "blocks.1.", "blocks.2.")
    for name, p in model.named_parameters():
        if name.startswith(lower_prefixes):
            p.requires_grad = not frozen


def fit_fold(
    X_dev,
    lens_dev,
    raw_scalars: np.ndarray,
    Y: np.ndarray,
    A: np.ndarray,
    tr: np.ndarray,
    va: np.ndarray,
    df: pd.DataFrame,
    cells: tuple[str, ...],
    pairs: tuple[tuple[str, str], ...],
    pretrain_state: dict | None,
    seed: int,
    epochs: int,
    freeze_epochs: int,
    bs: int,
    patience: int,
    min_rare: int,
    lr_body: float = 1e-3,
    lr_head: float = 3e-3,
    include_trunk: bool = True,
    quiet: bool = False,
) -> tuple[np.ndarray, dict]:
    import torch
    from branch_cnn import BranchCNN

    dev = X_dev.device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Fold-local scalar normalization (AGENTS.md rule 5 + Plan B §2)
    sc_mu = raw_scalars[tr].mean(axis=0)
    sc_sd = raw_scalars[tr].std(axis=0)
    sc_sd = np.where(sc_sd > 1e-6, sc_sd, 1.0)
    scalars_norm = ((raw_scalars - sc_mu) / sc_sd).astype(np.float32)
    sc_dev = torch.as_tensor(scalars_norm, dtype=torch.float32, device=dev)

    # Fold-local per-cell and per-pair target standardization
    ymask_all = np.isfinite(Y)
    mu = np.array([Y[tr, i][ymask_all[tr, i]].mean() for i in range(Y.shape[1])], dtype=np.float64)
    sd = np.array([Y[tr, i][ymask_all[tr, i]].std() for i in range(Y.shape[1])], dtype=np.float64)
    sd = np.where(sd > 1e-6, sd, 1.0)
    Yz = np.nan_to_num((Y - mu) / sd, nan=0.0).astype(np.float32)

    if len(pairs) > 0:
        D = np.column_stack([Y[:, cells.index(a)] - Y[:, cells.index(b)] for a, b in pairs])
        dmask_all = np.isfinite(D)
        dmu = np.array([D[tr, j][dmask_all[tr, j]].mean() for j in range(D.shape[1])], dtype=np.float64)
        dsd = np.array([D[tr, j][dmask_all[tr, j]].std() for j in range(D.shape[1])], dtype=np.float64)
        dsd = np.where(dsd > 1e-6, dsd, 1.0)
        Dz = np.nan_to_num((D - dmu) / dsd, nan=0.0).astype(np.float32)
    else:
        Dz = np.zeros((len(Y), 0), dtype=np.float32)
        dmask_all = np.zeros((len(Y), 0), dtype=bool)

    Yz_dev = torch.as_tensor(Yz, dtype=torch.float32, device=dev)
    ymask_dev = torch.as_tensor(ymask_all, dtype=torch.bool, device=dev)
    A_dev = torch.as_tensor(np.nan_to_num(A, nan=0.0), dtype=torch.float32, device=dev)
    Dz_dev = torch.as_tensor(Dz, dtype=torch.float32, device=dev)
    dmask_dev = torch.as_tensor(dmask_all, dtype=torch.bool, device=dev)

    in_ch = int(X_dev.shape[1])
    model = BranchCNN(len(cells), max(1, len(pairs)), in_ch=in_ch).to(dev)
    if pretrain_state is not None:
        filtered = {
            k: v for k, v in pretrain_state.items()
            if not k.startswith("head_") and (include_trunk or not k.startswith("trunk."))
        }
        missing, unexpected = model.load_state_dict(filtered, strict=False)
        assert not unexpected, f"Unexpected keys in pretrained state: {unexpected}"

    lower_prefixes = ("stem.", "stem_norm.", "blocks.0.", "blocks.1.", "blocks.2.")
    lower_params = [p for n, p in model.named_parameters() if n.startswith(lower_prefixes)]
    upper_params = [
        p for n, p in model.named_parameters()
        if not n.startswith(lower_prefixes) and not n.startswith("head")
    ]
    head_params = [p for n, p in model.named_parameters() if n.startswith("head")]

    # Rare-active cells determined dynamically (< 35% active on training fold) — AGENTS.md Rule 3
    rare_cols = [
        i for i in range(len(cells))
        if float(A[tr, i][ymask_all[tr, i]].mean()) < 0.35
    ]
    if rare_cols:
        rare_tr = np.zeros(len(tr), dtype=bool)
        for i in rare_cols:
            rare_tr |= (A[tr, i] == 1)
    else:
        rare_tr = (A[tr].max(axis=1) == 1)

    if pretrain_state is not None and freeze_epochs > 0:
        _set_lower_frozen(model, True)
    else:
        freeze_epochs = 0

    # Optimizer with three param groups: lower blocks (lr_body/10 after unfreeze),
    # upper body/trunk (lr_body -> lr_body*0.5), heads (lr_head)
    opt = torch.optim.AdamW(
        [
            {"params": lower_params, "lr": lr_body * 0.1 if pretrain_state is not None else lr_body},
            {"params": upper_params, "lr": lr_body * 0.5 if pretrain_state is not None else lr_body},
            {"params": head_params, "lr": lr_head},
        ],
        weight_decay=1e-2,
    )
    steps_per_ep = max(1, (len(tr) + bs - 1) // bs)
    total_steps = steps_per_ep * epochs
    warm = max(1, total_steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1.0 + np.cos(np.pi * (s - warm) / max(1, total_steps - warm))),
    )

    df_val = df.iloc[va].reset_index(drop=True)
    va_t = torch.as_tensor(va, dtype=torch.int64, device=dev)
    best_sc = float("-inf")
    best_pred = None
    best_state = None
    bad = 0

    for ep in range(epochs):
        if ep == freeze_epochs and freeze_epochs > 0:
            _set_lower_frozen(model, False)

        model.train()
        last_loss = 0.0
        for b in _batches(len(tr), bs, rng, rare_tr, min_rare):
            gi = torch.as_tensor(tr[b], dtype=torch.int64, device=dev)
            out = model(X_dev[gi], lens_dev[gi], sc_dev[gi])
            loss = _compute_loss_fast(
                out, Yz_dev[gi], ymask_dev[gi], A_dev[gi], Dz_dev[gi], dmask_dev[gi]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            last_loss = float(loss.detach())

        model.eval()
        with torch.no_grad():
            chunks = []
            for s in range(0, len(va), 128):
                sl = va_t[s:s + 128]
                o = model(X_dev[sl], lens_dev[sl], sc_dev[sl])
                chunks.append(o["reg"].float().cpu().numpy())
            pz = np.vstack(chunks)
        pred = pz * sd + mu
        sc = _val_b124(pred, df_val, cells)
        if sc > best_sc + 1e-6:
            best_sc = sc
            best_pred = pred
            best_state = {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            # Do not early-stop while lower layers are still frozen or just unfrozen
            if ep >= freeze_epochs + 5 and bad >= patience:
                break
        if not quiet and (ep % 10 == 0 or bad == 0):
            print(f"      ep {ep:2d}  loss {last_loss:7.4f}  val_sel {sc:7.3f}{' *' if bad == 0 else ''}")

    if best_pred is None:
        best_pred = pred
        best_state = {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()}

    ckpt_payload = {
        "state_dict_fp16": best_state,
        "cells": tuple(cells),
        "n_pairs": max(1, len(pairs)),
        "in_ch": in_ch,
        "target_mu": mu.astype(np.float32),
        "target_sd": sd.astype(np.float32),
        "scalar_mu": sc_mu.astype(np.float32),
        "scalar_sd": sc_sd.astype(np.float32),
        "seed": int(seed),
    }
    return best_pred, ckpt_payload


def run_cv(
    protocol: str,
    seeds: tuple[int, ...],
    pretrain_ckpt: str | None,
    ckpt_dir: str,
    epochs: int = 55,
    freeze_epochs: int = 5,
    bs: int = 16,
    patience: int = 12,
    min_rare: int = 4,
    lr_body: float = 1e-3,
    lr_head: float = 3e-3,
    include_trunk: bool = True,
    save_ckpts: bool = True,
    quiet: bool = False,
) -> np.ndarray:
    import torch
    from branch_cnn import device_of

    dev = device_of()
    df = pd.read_csv(TRAIN_TSV, sep="\t")
    punp = np.load(PUNP_NPY) if os.path.exists(PUNP_NPY) else None
    if punp is None:
        raise FileNotFoundError(f"Expected {PUNP_NPY} for 5-channel BranchCNN compatibility")

    X, lens, raw_scalars = encode_sequences(df["sequence"].tolist(), punp, maxlen=MAXLEN)
    Y = np.column_stack([df[f"log2_{c}"].to_numpy(dtype=float) for c in CELLS])
    A = np.column_stack([(df[f"active_{c}"] == 1).to_numpy().astype(float) for c in CELLS])

    pretrain_state = None
    if pretrain_ckpt:
        payload = torch.load(pretrain_ckpt, map_location="cpu", weights_only=False)
        pretrain_state = payload["backbone_state_dict"]
        print(f"  Loaded pretrained backbone from {pretrain_ckpt} "
              f"(stage1 metrics: {payload.get('metrics', {})})")

    X_dev = torch.as_tensor(X, dtype=torch.float32, device=dev)
    lens_dev = torch.as_tensor(lens, dtype=torch.int64, device=dev)
    splits = load_folds(FOLDS_NPZ, protocol)

    if save_ckpts:
        os.makedirs(ckpt_dir, exist_ok=True)

    seed_oofs = []
    for s in seeds:
        t_s = time.time()
        oof_s = np.full((len(df), len(CELLS)), np.nan, dtype=np.float64)
        print(f"  [protocol={protocol} seed={s} device={dev}]")
        for k, (tr, va) in enumerate(splits):
            t_f = time.time()
            pred_va, ckpt = fit_fold(
                X_dev, lens_dev, raw_scalars, Y, A, tr, va, df,
                CELLS, PAIRS, pretrain_state,
                seed=s * 100 + k,
                epochs=epochs,
                freeze_epochs=freeze_epochs,
                bs=bs,
                patience=patience,
                min_rare=min_rare,
                lr_body=lr_body,
                lr_head=lr_head,
                include_trunk=include_trunk,
                quiet=quiet,
            )
            oof_s[va] = pred_va
            if save_ckpts:
                ckpt_path = os.path.join(ckpt_dir, f"{protocol}_s{s}_f{k}.pt")
                torch.save(ckpt, ckpt_path)
            if not quiet:
                print(f"    fold {k} done in {time.time() - t_f:.1f}s")
        seed_oofs.append(oof_s)
        print(f"  seed {s} finished in {time.time() - t_s:.1f}s")

    oof_mean = np.mean(np.stack(seed_oofs, axis=0), axis=0)
    assert np.isfinite(oof_mean).all(), "OOF contains non-finite predictions"
    # Match exact NaN pattern of truth table so check_oof nan_pattern passes with 0 extras
    oof_mean[np.isnan(Y)] = np.nan
    return oof_mean


# ---------------------------------------------------- predict.py branch API

class CNNPreBranch:
    """Inference branch conforming to `harness/ml/05-branch-interface.md`."""

    def __init__(self, name: str = "cnnpre", ckpt_dir: str = CKPT_DIR,
                 ckpt_glob: str = "cluster_s*_f*.pt", device: str | None = None,
                 workers: int = 4, **_):
        self.name = name
        self.ckpt_dir = ckpt_dir
        self.ckpt_glob = ckpt_glob
        self.device = device
        self.workers = int(workers)

    def _ckpt_paths(self) -> list[str]:
        paths = sorted(glob.glob(os.path.join(self.ckpt_dir, self.ckpt_glob)))
        if not paths:
            paths = sorted(
                p for p in glob.glob(os.path.join(self.ckpt_dir, "*.pt"))
                if not os.path.basename(p).startswith("pretrain_")
            )
        return paths

    def available(self) -> bool:
        return len(self._ckpt_paths()) > 0

    def why_unavailable(self) -> str:
        return f"no fold checkpoints matching {self.ckpt_glob} in {self.ckpt_dir}/"

    def predict_log2(self, sequences: list[str], cells: tuple[str, ...]) -> dict[str, np.ndarray]:
        import torch
        from branch_cnn import BranchCNN, device_of

        paths = self._ckpt_paths()
        if not paths:
            raise FileNotFoundError(self.why_unavailable())

        dev = torch.device(self.device) if self.device else device_of()
        first = torch.load(paths[0], map_location="cpu", weights_only=False)
        in_ch = int(first.get("in_ch", 5))
        punp = None
        if in_ch == 5:
            punp = compute_punp_padded(sequences, cache_dir=self.ckpt_dir, workers=self.workers)

        X, lens, raw_scalars = encode_sequences(sequences, punp, maxlen=None)
        X_dev = torch.as_tensor(X, dtype=torch.float32, device=dev)
        lens_dev = torch.as_tensor(lens, dtype=torch.int64, device=dev)

        acc = {c: np.zeros(len(sequences), dtype=np.float64) for c in cells}
        for p in paths:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            ck_cells = tuple(ck["cells"])
            model = BranchCNN(len(ck_cells), int(ck["n_pairs"]), in_ch=int(ck["in_ch"]))
            sd_fp32 = {k: v.float() for k, v in ck["state_dict_fp16"].items()}
            model.load_state_dict(sd_fp32, strict=True)
            model.to(dev).eval()

            sc_norm = (raw_scalars - ck["scalar_mu"]) / ck["scalar_sd"]
            sc_dev = torch.as_tensor(sc_norm.astype(np.float32), dtype=torch.float32, device=dev)

            preds = []
            with torch.no_grad():
                for s in range(0, len(sequences), 128):
                    o = model(X_dev[s:s + 128], lens_dev[s:s + 128], sc_dev[s:s + 128])
                    preds.append(o["reg"].float().cpu().numpy())
            pz = np.vstack(preds)
            pred_log2 = pz * ck["target_sd"] + ck["target_mu"]
            for c in cells:
                if c not in ck_cells:
                    raise ValueError(f"Checkpoint {p} lacks requested cell '{c}' (has {ck_cells})")
                acc[c] += pred_log2[:, ck_cells.index(c)]

        n_ck = float(len(paths))
        return {c: (acc[c] / n_ck).astype(float) for c in cells}


def make_branch(**spec) -> CNNPreBranch:
    return CNNPreBranch(**spec)


def _self_test() -> None:
    import tempfile
    import torch
    from branch_cnn import BranchCNN

    # 1. Dynamic cell count test (AGENTS.md rule 3: 4 synthetic cell types)
    cells4 = ("c1", "c2", "c3", "c4")
    m4 = BranchCNN(len(cells4), 6, in_ch=5)
    m4.eval()
    seqs = ["ACGT" * 80, "GGCCAA" * 60]
    punp = np.full((2, 400), 0.5, dtype=np.float16)
    X, lens, sc = encode_sequences(seqs, punp, maxlen=400)
    with torch.no_grad():
        out = m4(torch.as_tensor(X), torch.as_tensor(lens), torch.as_tensor(sc))
    assert out["reg"].shape == (2, 4) and torch.isfinite(out["reg"]).all()

    # 2. End-to-end CNNPreBranch checkpoint roundtrip on unseen sequences
    with tempfile.TemporaryDirectory() as td:
        ck_path = os.path.join(td, "cluster_s42_f0.pt")
        torch.save(
            {
                "state_dict_fp16": {k: v.to(torch.float16) for k, v in m4.state_dict().items()},
                "cells": cells4,
                "n_pairs": 6,
                "in_ch": 5,
                "target_mu": np.zeros(4, dtype=np.float32),
                "target_sd": np.ones(4, dtype=np.float32),
                "scalar_mu": np.zeros(2, dtype=np.float32),
                "scalar_sd": np.ones(2, dtype=np.float32),
                "seed": 42,
            },
            ck_path,
        )
        br = make_branch(ckpt_dir=td, workers=1, device="cpu")
        assert br.available()
        pred = br.predict_log2(["ACGT" * 75, "TGCA" * 90], cells4)
        assert set(pred.keys()) == set(cells4)
        for c in cells4:
            assert pred[c].shape == (2,) and np.isfinite(pred[c]).all()
    print("branch_cnnpre self-test PASSED (dynamic cells, fp16 checkpoint roundtrip, ViennaRNA punp)")


def main() -> None:
    if len(sys.argv) == 5 and sys.argv[1] == "--punp-shard":
        in_p, out_p, max_l = sys.argv[2], sys.argv[3], int(sys.argv[4])
        with open(in_p, "r", encoding="ascii") as f:
            seqs = [line.strip() for line in f if line.strip()]
        arr = np.zeros((len(seqs), max_l), dtype=np.float16)
        for i, s in enumerate(seqs):
            r = _punp_worker(s)
            L = min(len(r), max_l)
            arr[i, :L] = r[:L]
        np.save(out_p, arr)
        return

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", default="both", choices=("cluster", "family", "both"))
    ap.add_argument("--seeds", default="42,43,44", help="Comma-separated seeds")
    ap.add_argument("--pretrain-ckpt", default=PRETRAIN_CKPT,
                    help="Path to Stage-1 backbone checkpoint (empty string for scratch ablation)")
    ap.add_argument("--ckpt-dir", default=CKPT_DIR)
    ap.add_argument("--epochs", type=int, default=55)
    ap.add_argument("--freeze-epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--min-rare-active", type=int, default=4)
    ap.add_argument("--lr-body", type=float, default=1e-3)
    ap.add_argument("--lr-head", type=float, default=3e-3)
    ap.add_argument("--no-trunk", action="store_true", help="Transfer conv+pool only, fresh trunk")
    ap.add_argument("--no-save-ckpts", action="store_true")
    ap.add_argument("--out-prefix", default="artifacts/oof_cnnpre")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
    protocols = ("cluster", "family") if args.protocol == "both" else (args.protocol,)
    pre_ckpt = args.pretrain_ckpt if (args.pretrain_ckpt and os.path.exists(args.pretrain_ckpt)) else None
    if args.pretrain_ckpt and pre_ckpt is None:
        raise FileNotFoundError(f"Pretrain checkpoint not found: {args.pretrain_ckpt}")

    for proto in protocols:
        t0 = time.time()
        oof = run_cv(
            protocol=proto,
            seeds=seeds,
            pretrain_ckpt=pre_ckpt,
            ckpt_dir=args.ckpt_dir,
            epochs=args.epochs,
            freeze_epochs=args.freeze_epochs,
            bs=args.batch_size,
            patience=args.patience,
            min_rare=args.min_rare_active,
            lr_body=args.lr_body,
            lr_head=args.lr_head,
            include_trunk=not args.no_trunk,
            save_ckpts=not args.no_save_ckpts,
            quiet=args.quiet,
        )
        out_path = f"{args.out_prefix}_{proto}.npy"
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        np.save(out_path, oof)
        df_guids = pd.read_csv(TRAIN_TSV, sep="\t", usecols=["guid"])["guid"].to_numpy().astype("U")
        np.save(f"{args.out_prefix}_{proto}.guid.npy", df_guids)
        print(f"Wrote {out_path} {oof.shape} (+ .guid.npy) in {time.time() - t0:.1f}s")
        print(f"Validate with: .venv/bin/python src/check_oof.py {out_path} --protocol {proto}")


if __name__ == "__main__":
    main()
