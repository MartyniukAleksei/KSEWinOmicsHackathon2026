"""Resumable RNA-FM v2 fine-tuning for M4 on Colab A100.

Key improvements over v1 (19.80 cluster / 1.87 family):
1. Learnable weighted layer-mix across all 13 RNA-FM hidden states (biasing init
   toward mid-late layers, which already beat last-layer embeddings by +3.3 pts).
2. Partial unfreezing: freeze embeddings + bottom 8 layers, fine-tune top 4
   layers with discriminative LR + cosine schedule + 10% warmup (prevents
   catastrophic forgetting on 1,348 sequences).
3. Position- & motif-aware pooling: [mean, max, attention, 5'-100nt, 3'-100nt]
   plus sequence-derived log(length) and GC content.
4. Competition-aligned multi-task loss:
   - per-cell standardized SmoothL1 (so hepa gets equal gradient weight),
   - active-detection BCE auxiliary head (Block 1),
   - in-batch Pearson correlation per cell (Block 2) and across cell-type
     pairwise differences Delta_ij (Block 4).
5. Checkpoint selection & early stopping on validation (B1 + B2 + B4) proxy,
   NOT raw MSE.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from multimolecule import RnaFmModel, RnaTokenizer


MODEL_ID = "multimolecule/rnafm"
CELLS = ("mtubes", "tcell", "hepa")
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "WinOmicsHack_YP_IRES_train.tsv"
FOLDS = ROOT / "folds.npz"
OUT = Path(os.environ.get("M4_V2_OUT", "/content/drive/MyDrive/WinOmics_M4_v2"))
MAX_TOKENS = 1026


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return 0.0
    r = float(spearmanr(a[m], b[m]).statistic)
    return 0.0 if not np.isfinite(r) else r


def val_competition_proxy(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Compute rank-based competition blocks (B1 + B2 + B4) on a validation fold."""
    n_cells = truth.shape[1]
    b1_list, b2_list = [], []
    for c in range(n_cells):
        m = np.isfinite(truth[:, c]) & np.isfinite(pred[:, c])
        if m.sum() < 10:
            b1_list.append(0.0)
            b2_list.append(0.0)
            continue
        yt, yp = truth[m, c], pred[m, c]
        act = yt > 0
        pi = float(act.mean())
        if 0 < act.sum() < len(yt):
            ap = float(average_precision_score(act.astype(int), yp))
            b1_c = max(0.0, (ap - pi) / (1.0 - pi)) if pi < 1.0 else 0.0
        else:
            b1_c = 0.0
        b1_list.append(b1_c)
        rho_act = safe_spearman(yp[act], yt[act]) if act.sum() >= 3 else 0.0
        b2_list.append(max(0.0, rho_act))

    b4_list = []
    for i in range(n_cells):
        for j in range(i + 1, n_cells):
            m = (np.isfinite(truth[:, i]) & np.isfinite(truth[:, j])
                 & np.isfinite(pred[:, i]) & np.isfinite(pred[:, j]))
            if m.sum() >= 10:
                rho_d = safe_spearman(pred[m, i] - pred[m, j],
                                      truth[m, i] - truth[m, j])
                b4_list.append(max(0.0, rho_d))
            else:
                b4_list.append(0.0)

    b1 = 21.0 * float(np.mean(b1_list))
    b2 = 18.0 * float(np.mean(b2_list))
    b4 = 21.0 * float(np.mean(b4_list)) if b4_list else 0.0
    return {
        "b1": b1,
        "b2": b2,
        "b4": b4,
        "proxy_total": b1 + b2 + b4,
        "rho_all": [safe_spearman(pred[:, c], truth[:, c]) for c in range(n_cells)],
    }


class Rows(Dataset):
    def __init__(self, ids, scalars, y, row_indices):
        self.ids = ids
        self.scalars = scalars
        self.y = y
        self.rows = np.asarray(row_indices)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        j = int(self.rows[i])
        return self.ids[j], self.scalars[j], self.y[j], j


def collate(rows, pad_id):
    ids, scalars, targets, indices = zip(*rows)
    length = max(map(len, ids))
    x = torch.full((len(ids), length), pad_id, dtype=torch.long)
    mask = torch.zeros_like(x)
    for i, seq in enumerate(ids):
        x[i, : len(seq)] = torch.as_tensor(seq)
        mask[i, : len(seq)] = 1
    return (
        x,
        mask,
        torch.as_tensor(np.stack(scalars), dtype=torch.float32),
        torch.as_tensor(np.stack(targets), dtype=torch.float32),
        np.asarray(indices),
    )


class PredictorV2(nn.Module):
    def __init__(self, backbone, n_cells: int, n_scalars: int = 2, unfreeze_top: int = 4):
        super().__init__()
        self.backbone = backbone
        n_layers = backbone.config.num_hidden_layers + 1  # embeddings + 12 layers = 13
        h = backbone.config.hidden_size

        # Freeze everything first, then unfreeze top N transformer layers + final norm
        for p in self.backbone.parameters():
            p.requires_grad = False
        if hasattr(self.backbone, "encoder") and hasattr(self.backbone.encoder, "layer"):
            layers = self.backbone.encoder.layer
            for layer in layers[-unfreeze_top:]:
                for p in layer.parameters():
                    p.requires_grad = True
            if hasattr(self.backbone.encoder, "emb_layer_norm_after"):
                for p in self.backbone.encoder.emb_layer_norm_after.parameters():
                    p.requires_grad = True
        else:
            # Fallback: unfreeze last 30% of named parameters
            params = list(self.backbone.parameters())
            for p in params[int(0.7 * len(params)):]:
                p.requires_grad = True

        # Learnable layer mixing, initialized gently toward mid-late layers (6..11)
        init_w = torch.zeros(n_layers)
        for idx in range(max(0, n_layers - 7), n_layers - 1):
            init_w[idx] = 0.5
        self.layer_logits = nn.Parameter(init_w)

        self.attn_score = nn.Sequential(
            nn.Linear(h, h // 4),
            nn.Tanh(),
            nn.Linear(h // 4, 1),
        )
        feat_dim = 5 * h + n_scalars
        self.trunk = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(0.25),
            nn.Linear(feat_dim, 512),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.reg_head = nn.Linear(512, n_cells)
        self.clf_head = nn.Linear(512, n_cells)

    def forward(self, x, mask, scalars):
        out = self.backbone(input_ids=x, attention_mask=mask, output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=0)  # [L, B, T, H]
        w = torch.softmax(self.layer_logits, dim=0).view(-1, 1, 1, 1)
        hidden = (hs * w).sum(dim=0)  # [B, T, H]

        # Exclude BOS (pos 0) and EOS (last valid token) when pooling nucleotides
        lengths = mask.sum(dim=1)  # [B]
        pos = torch.arange(hidden.size(1), device=x.device).unsqueeze(0)  # [1, T]
        nuc_mask = (pos >= 1) & (pos < (lengths.unsqueeze(1) - 1))  # [B, T]
        nuc_f = nuc_mask.float().unsqueeze(-1)

        # 1. Global mean pool
        mean_pool = (hidden * nuc_f).sum(dim=1) / nuc_f.sum(dim=1).clamp(min=1.0)

        # 2. Global max pool
        masked_h = hidden.masked_fill(~nuc_mask.unsqueeze(-1), -1e4)
        max_pool = masked_h.max(dim=1).values

        # 3. Attention pool
        attn_logits = self.attn_score(hidden).squeeze(-1)
        attn_logits = attn_logits.masked_fill(~nuc_mask, -1e4)
        attn_w = torch.softmax(attn_logits, dim=1).unsqueeze(-1)
        attn_pool = (hidden * attn_w).sum(dim=1)

        # 4. 5' first 100 nt mean pool
        m5 = nuc_mask & (pos <= 100)
        m5_f = m5.float().unsqueeze(-1)
        pool_5p = (hidden * m5_f).sum(dim=1) / m5_f.sum(dim=1).clamp(min=1.0)

        # 5. 3' last 100 nt mean pool
        m3 = nuc_mask & (pos >= (lengths.unsqueeze(1) - 101))
        m3_f = m3.float().unsqueeze(-1)
        pool_3p = (hidden * m3_f).sum(dim=1) / m3_f.sum(dim=1).clamp(min=1.0)

        feats = torch.cat([mean_pool, max_pool, attn_pool, pool_5p, pool_3p, scalars], dim=-1)
        z = self.trunk(feats)
        return self.reg_head(z), self.clf_head(z)


def batch_pearson_loss(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """1 - Pearson correlation averaged over columns with >= 4 finite items."""
    losses = []
    for c in range(pred.size(1)):
        m = valid[:, c]
        if m.sum() < 4:
            continue
        p = pred[m, c]
        t = target[m, c]
        p = p - p.mean()
        t = t - t.mean()
        denom = torch.sqrt((p * p).sum().clamp(min=1e-8) * (t * t).sum().clamp(min=1e-8))
        losses.append(1.0 - (p * t).sum() / denom)
    if not losses:
        return pred.new_tensor(0.0)
    return torch.stack(losses).mean()


def batch_diff_corr_loss(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """1 - Pearson correlation on pairwise cell-type differences (Block 4)."""
    n_cells = pred.size(1)
    losses = []
    for i in range(n_cells):
        for j in range(i + 1, n_cells):
            m = valid[:, i] & valid[:, j]
            if m.sum() < 4:
                continue
            dp = pred[m, i] - pred[m, j]
            dt = target[m, i] - target[m, j]
            dp = dp - dp.mean()
            dt = dt - dt.mean()
            denom = torch.sqrt((dp * dp).sum().clamp(min=1e-8) * (dt * dt).sum().clamp(min=1e-8))
            losses.append(1.0 - (dp * dt).sum() / denom)
    if not losses:
        return pred.new_tensor(0.0)
    return torch.stack(losses).mean()


def predict_fold(model, loader, device, n_rows, n_cells, mu, sd):
    model.eval()
    out_reg = np.full((n_rows, n_cells), np.nan, dtype=np.float32)
    out_clf = np.full((n_rows, n_cells), np.nan, dtype=np.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, mask, scalars, _, indices in loader:
            reg_z, clf_l = model(x.to(device), mask.to(device), scalars.to(device))
            out_reg[indices] = reg_z.float().cpu().numpy() * sd + mu
            out_clf[indices] = clf_l.float().cpu().numpy()
    return out_reg, out_clf


def one_fold(args, ids, raw_scalars, y, fold_ids, fold):
    n_cells = len(CELLS)
    name = f"{args.protocol}_s{args.seed}_f{fold}"
    dest = OUT / name
    done = dest / "done.json"
    if done.exists() and (dest / "oof.npy").exists() and (dest / "model.pt").exists():
        print(f"SKIP {name}: completed checkpoint", flush=True)
        return
    dest.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed + fold)

    tr = np.flatnonzero(fold_ids != fold)
    va = np.flatnonzero(fold_ids == fold)

    # Fit target & scalar standardization strictly on training fold
    mu = np.nanmean(y[tr], axis=0).astype(np.float32)
    sd = np.nanstd(y[tr], axis=0).astype(np.float32)
    sd = np.where(sd < 1e-4, 1.0, sd)

    sc_mu = raw_scalars[tr].mean(axis=0, keepdims=True)
    sc_sd = raw_scalars[tr].std(axis=0, keepdims=True)
    sc_sd = np.where(sc_sd < 1e-4, 1.0, sc_sd)
    scalars = ((raw_scalars - sc_mu) / sc_sd).astype(np.float32)

    # Per-cell BCE pos_weight capped to [0.5, 5.0]
    pos_w = []
    for c in range(n_cells):
        yc = y[tr, c]
        m = np.isfinite(yc)
        pos = float((yc[m] > 0).sum())
        neg = float((yc[m] <= 0).sum())
        w = neg / max(pos, 1.0)
        pos_w.append(min(5.0, max(0.5, w)))
    pos_weight = torch.tensor(pos_w, dtype=torch.float32, device="cuda")

    tokenizer = RnaTokenizer.from_pretrained(MODEL_ID)
    pad_id = tokenizer.pad_token_id
    train_loader = DataLoader(
        Rows(ids, scalars, y, tr),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        collate_fn=lambda rows: collate(rows, pad_id),
    )
    valid_loader = DataLoader(
        Rows(ids, scalars, y, va),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda rows: collate(rows, pad_id),
    )

    backbone = RnaFmModel.from_pretrained(MODEL_ID)
    assert backbone.config.max_position_embeddings >= max(map(len, ids))
    model = PredictorV2(backbone, n_cells=n_cells, n_scalars=scalars.shape[1],
                        unfreeze_top=args.unfreeze_top).cuda()

    bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [p for n, p in model.named_parameters()
                   if p.requires_grad and not n.startswith("backbone.")]
    optimizer = torch.optim.AdamW([
        {"params": bb_params, "lr": args.lr, "weight_decay": 0.03},
        {"params": head_params, "lr": args.head_lr, "weight_decay": 0.03},
    ])

    steps_per_epoch = math.ceil(len(train_loader) / args.accumulate)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(0.10 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    huber = nn.SmoothL1Loss(beta=1.0, reduction="none")
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    mu_t = torch.tensor(mu, dtype=torch.float32, device="cuda")
    sd_t = torch.tensor(sd, dtype=torch.float32, device="cuda")

    best_proxy = -1.0
    best_mse = float("inf")
    best_epoch = 0
    bad_epochs = 0
    started = time.time()

    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        n_steps = 0
        for step, (x, mask, sc, targets, _) in enumerate(train_loader):
            x, mask, sc, targets = x.cuda(), mask.cuda(), sc.cuda(), targets.cuda()
            valid = torch.isfinite(targets)
            y_clean = torch.nan_to_num(targets, nan=0.0)
            y_z = (y_clean - mu_t) / sd_t
            y_act = (y_clean > 0).float()

            with torch.autocast("cuda", dtype=torch.bfloat16):
                reg_z, clf_l = model(x, mask, sc)

            reg_z_f = reg_z.float()
            clf_l_f = clf_l.float()

            # 1. Per-cell balanced SmoothL1 on standardized targets
            l_reg_mat = huber(reg_z_f, y_z) * valid
            l_reg = sum(
                l_reg_mat[:, c].sum() / valid[:, c].sum().clamp(min=1)
                for c in range(n_cells)
            ) / n_cells

            # 2. Per-cell balanced active BCE
            l_bce_mat = bce(clf_l_f, y_act) * valid
            l_bce = sum(
                l_bce_mat[:, c].sum() / valid[:, c].sum().clamp(min=1)
                for c in range(n_cells)
            ) / n_cells

            # 3. In-batch ranking (Pearson per cell) + cell-type diff (Block 4)
            pred_log2 = reg_z_f * sd_t + mu_t
            l_corr_cell = batch_pearson_loss(reg_z_f, y_z, valid)
            l_corr_diff = batch_diff_corr_loss(pred_log2, y_clean, valid)

            loss = l_reg + 0.4 * l_bce + 0.5 * l_corr_cell + 0.5 * l_corr_diff
            (loss / args.accumulate).backward()

            if (step + 1) % args.accumulate == 0 or (step + 1) == len(train_loader):
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            loss_sum += float(loss.item())
            n_steps += 1

        pred_reg, _ = predict_fold(model, valid_loader, "cuda", len(y), n_cells, mu, sd)
        m = np.isfinite(y[va])
        val_mse = float(np.mean((pred_reg[va][m] - y[va][m]) ** 2))
        metrics = val_competition_proxy(pred_reg[va], y[va])
        proxy = metrics["proxy_total"]
        rhos = " ".join(f"{c}={r:+.3f}" for c, r in zip(CELLS, metrics["rho_all"]))
        print(
            f"{name} ep {epoch+1:02d}/{args.epochs} loss={loss_sum/n_steps:.3f} "
            f"val_mse={val_mse:.3f} B1={metrics['b1']:5.2f} B2={metrics['b2']:5.2f} "
            f"B4={metrics['b4']:5.2f} proxy={proxy:5.2f} [{rhos}] t={time.time()-started:.0f}s",
            flush=True,
        )

        if proxy > best_proxy:
            best_proxy = proxy
            best_mse = val_mse
            best_epoch = epoch + 1
            bad_epochs = 0
            # Save only trainable weights (top layers + head) + metadata for compact checkpoint
            trainable_sd = {k: v.cpu() for k, v in model.state_dict().items()
                            if not k.startswith("backbone.") or
                            dict(model.named_parameters()).get(k, None) is None or
                            dict(model.named_parameters())[k].requires_grad}
            torch.save({
                "trainable_state": trainable_sd,
                "model_id": MODEL_ID,
                "cells": CELLS,
                "unfreeze_top": args.unfreeze_top,
                "mu": mu.tolist(),
                "sd": sd.tolist(),
                "sc_mu": sc_mu.tolist(),
                "sc_sd": sc_sd.tolist(),
                "seed": args.seed,
                "fold": fold,
                "epoch": epoch + 1,
                "val_proxy": best_proxy,
            }, dest / "model.pt.tmp")
            os.replace(dest / "model.pt.tmp", dest / "model.pt")
            np.save(dest / "oof.npy.tmp", pred_reg[va])
            os.replace(dest / "oof.npy.tmp.npy", dest / "oof.npy")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience and epoch + 1 >= 6:
                print(f"{name} early stop at epoch {epoch+1} (best ep {best_epoch}, proxy {best_proxy:.2f})", flush=True)
                break

    meta = {
        "protocol": args.protocol,
        "seed": args.seed,
        "fold": fold,
        "n_train": int(len(tr)),
        "n_valid": int(len(va)),
        "best_proxy": round(best_proxy, 3),
        "best_mse": round(best_mse, 4),
        "best_epoch": best_epoch,
        "elapsed_s": round(time.time() - started, 1),
        "model_id": MODEL_ID,
        "unfreeze_top": args.unfreeze_top,
        "max_token_length": max(map(len, ids)),
    }
    done.write_text(json.dumps(meta, indent=2))
    print(f"DONE {name} {meta}", flush=True)
    del model, optimizer, scheduler
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--protocol", choices=("cluster", "family"), required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fold", type=int, choices=range(5))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--accumulate", type=int, default=1)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--unfreeze-top", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--head-lr", type=float, default=5e-4)
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA, sep="\t")
    folds = np.load(FOLDS)
    assert df.guid.tolist() == folds["guid"].tolist()
    y = df[[f"log2_{c}" for c in CELLS]].to_numpy(np.float32)

    seqs = df.sequence.astype(str).tolist()
    raw_scalars = np.array([
        [math.log(len(s) / 600.0), (s.count("G") + s.count("C")) / max(len(s), 1)]
        for s in seqs
    ], dtype=np.float32)

    tokenizer = RnaTokenizer.from_pretrained(MODEL_ID)
    ids = [tokenizer(s.replace("T", "U"), add_special_tokens=True)["input_ids"]
           for s in seqs]
    lengths = list(map(len, ids))
    assert max(lengths) <= MAX_TOKENS, (max(lengths), MAX_TOKENS)
    assert min(lengths) >= 300
    print(f"RNA-FM v2 tokens min={min(lengths)} max={max(lengths)} rows={len(ids)}", flush=True)

    fold_ids = folds[args.protocol]
    for fold in ([args.fold] if args.fold is not None else range(5)):
        one_fold(args, ids, raw_scalars, y, fold_ids, fold)


if __name__ == "__main__":
    main()
