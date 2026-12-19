"""Resumeable RNA-FM full fine-tuning for the M4 challenger on Colab A100.

Run one fold first: python train.py --protocol cluster --seed 42 --fold 0
Then: python train.py --protocol cluster --seed 42
      python train.py --protocol family --seed 42
Every completed fold is saved to Drive before the next one starts.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from multimolecule import RnaFmModel, RnaTokenizer


MODEL_ID = "multimolecule/rnafm"
CELLS = ("mtubes", "tcell", "hepa")
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "WinOmicsHack_YP_IRES_train.tsv"
FOLDS = ROOT / "folds.npz"
OUT = Path(os.environ.get("M4_OUT", "/content/drive/MyDrive/WinOmics_M4"))
MAX_TOKENS = 1026


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


class Rows(Dataset):
    def __init__(self, ids, y, row_indices):
        self.ids, self.y, self.rows = ids, y, np.asarray(row_indices)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        j = int(self.rows[i])
        return self.ids[j], self.y[j], j


def collate(rows, pad_id):
    ids, targets, indices = zip(*rows)
    length = max(map(len, ids))
    x = torch.full((len(ids), length), pad_id, dtype=torch.long)
    mask = torch.zeros_like(x)
    for i, seq in enumerate(ids):
        x[i, : len(seq)] = torch.as_tensor(seq)
        mask[i, : len(seq)] = 1
    return x, mask, torch.as_tensor(np.stack(targets), dtype=torch.float32), np.asarray(indices)


class Predictor(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        h = backbone.config.hidden_size
        self.head = nn.Sequential(nn.LayerNorm(h), nn.Dropout(0.1), nn.Linear(h, len(CELLS)))

    def forward(self, x, mask):
        hidden = self.backbone(input_ids=x, attention_mask=mask).last_hidden_state
        pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1).clamp(min=1)[:, None]
        return self.head(pooled)


def predict(model, loader, device, n_rows):
    model.eval()
    out = np.full((n_rows, len(CELLS)), np.nan, dtype=np.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, mask, _, indices in loader:
            out[indices] = model(x.to(device), mask.to(device)).float().cpu().numpy()
    return out


def one_fold(args, ids, y, fold_ids, fold):
    name = f"{args.protocol}_s{args.seed}_f{fold}"
    dest = OUT / name
    done = dest / "done.json"
    if done.exists() and (dest / "oof.npy").exists() and (dest / "model.pt").exists():
        print(f"SKIP {name}: completed checkpoint", flush=True)
        return
    dest.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed + fold)
    tr, va = np.flatnonzero(fold_ids != fold), np.flatnonzero(fold_ids == fold)
    tokenizer = RnaTokenizer.from_pretrained(MODEL_ID)
    pad_id = tokenizer.pad_token_id
    train_loader = DataLoader(Rows(ids, y, tr), batch_size=args.batch_size, shuffle=True,
                              num_workers=0, collate_fn=lambda rows: collate(rows, pad_id))
    valid_loader = DataLoader(Rows(ids, y, va), batch_size=args.batch_size, shuffle=False,
                              num_workers=0, collate_fn=lambda rows: collate(rows, pad_id))
    backbone = RnaFmModel.from_pretrained(MODEL_ID)
    assert backbone.config.max_position_embeddings >= max(map(len, ids)), (
        backbone.config.max_position_embeddings, max(map(len, ids)))
    model = Predictor(backbone).cuda()
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.lr},
        {"params": model.head.parameters(), "lr": args.head_lr},
    ], weight_decay=0.01)
    best = float("inf")
    started = time.time()
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_sum = train_count = 0
        for step, (x, mask, targets, _) in enumerate(train_loader):
            x, mask, targets = x.cuda(), mask.cuda(), targets.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x, mask)
                valid = torch.isfinite(targets)
                loss = ((pred.float() - torch.nan_to_num(targets)) ** 2 * valid).sum() / valid.sum().clamp(min=1)
            (loss / args.accumulate).backward()
            if (step + 1) % args.accumulate == 0 or step + 1 == len(train_loader):
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            train_sum += float(loss.item())
            train_count += 1
            if (step + 1) % 100 == 0:
                print(f"{name} epoch {epoch+1} step {step+1}/{len(train_loader)} loss {train_sum/train_count:.4f}", flush=True)
        pred = predict(model, valid_loader, "cuda", len(y))
        m = np.isfinite(y[va])
        val_loss = float(np.mean((pred[va][m] - y[va][m]) ** 2))
        print(f"{name} epoch {epoch+1} train {train_sum/train_count:.4f} val {val_loss:.4f} elapsed {time.time()-started:.0f}s", flush=True)
        if val_loss < best:
            best = val_loss
            torch.save({"backbone": model.backbone.state_dict(), "head": model.head.state_dict(),
                        "model_id": MODEL_ID, "cells": CELLS, "seed": args.seed, "fold": fold,
                        "epoch": epoch + 1}, dest / "model.pt.tmp")
            os.replace(dest / "model.pt.tmp", dest / "model.pt")
            np.save(dest / "oof.npy.tmp", pred[va])
            os.replace(dest / "oof.npy.tmp.npy", dest / "oof.npy")
        if epoch >= 2 and val_loss > best * 1.03:
            break
    meta = {"protocol": args.protocol, "seed": args.seed, "fold": fold,
            "n_train": len(tr), "n_valid": len(va), "best_mse": best,
            "elapsed_s": round(time.time()-started, 1), "model_id": MODEL_ID,
            "max_token_length": max(map(len, ids))}
    done.write_text(json.dumps(meta, indent=2))
    print(f"DONE {name} {meta}", flush=True)
    del model, optimizer
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--protocol", choices=("cluster", "family"), required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fold", type=int, choices=range(5))
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--accumulate", type=int, default=8)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--head-lr", type=float, default=1e-4)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA, sep="\t")
    folds = np.load(FOLDS)
    assert df.guid.tolist() == folds["guid"].tolist()
    y = df[[f"log2_{c}" for c in CELLS]].to_numpy(np.float32)
    tokenizer = RnaTokenizer.from_pretrained(MODEL_ID)
    ids = [tokenizer(s.replace("T", "U"), add_special_tokens=True)["input_ids"]
           for s in df.sequence]
    lengths = list(map(len, ids))
    assert max(lengths) <= MAX_TOKENS, (max(lengths), MAX_TOKENS)
    assert min(lengths) >= 300
    print(f"RNA-FM tokens min={min(lengths)} max={max(lengths)} rows={len(ids)}", flush=True)
    fold_ids = folds[args.protocol]
    for fold in ([args.fold] if args.fold is not None else range(5)):
        one_fold(args, ids, y, fold_ids, fold)


if __name__ == "__main__":
    main()
