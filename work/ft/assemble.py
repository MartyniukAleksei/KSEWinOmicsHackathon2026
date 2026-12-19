"""Assemble M4's per-fold Drive predictions into contract-compliant OOF matrices.

Copy the completed ``<protocol>_s<seed>_f<fold>`` directories from Drive under
``--checkpoint-dir``. This script refuses missing or mismatched folds and masks
unmeasured targets before writing ``artifacts/oof_rnafm_<protocol>.npy``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from config import CELLS  # noqa: E402


def assemble(root: Path, checkpoints: Path, protocol: str, seeds: tuple[int, ...], out: Path) -> Path:
    df = pd.read_csv(root / "Data/WinOmicsHack_YP_IRES_train.tsv", sep="\t")
    with np.load(root / "artifacts/folds.npz", allow_pickle=False) as folds:
        assert np.array_equal(folds["guid"], df.guid.to_numpy(dtype="U"))
        fold_ids = folds[protocol]
    truth = df[[f"log2_{c}" for c in CELLS]].to_numpy(float)
    matrices = []
    for seed in seeds:
        matrix = np.full(truth.shape, np.nan)
        for fold in range(5):
            folder = checkpoints / f"{protocol}_s{seed}_f{fold}"
            meta = json.loads((folder / "done.json").read_text())
            assert (meta["protocol"], meta["seed"], meta["fold"]) == (protocol, seed, fold)
            rows = np.flatnonzero(fold_ids == fold)
            pred = np.load(folder / "oof.npy", allow_pickle=False)
            assert pred.shape == (len(rows), len(CELLS)), (folder, pred.shape, len(rows))
            assert np.isfinite(pred).all(), folder
            matrix[rows] = pred
        assert np.isfinite(matrix).all(), (protocol, seed)
        matrix[~np.isfinite(truth)] = np.nan
        matrices.append(matrix)
    result = np.nanmean(np.stack(matrices), axis=0)
    assert np.array_equal(np.isnan(result), np.isnan(truth))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, result.astype(np.float64))
    print(f"{protocol} seeds={seeds} {out} shape={result.shape} finite={np.isfinite(result).sum()}")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--protocols", nargs="+", choices=("cluster", "family"), default=["cluster", "family"])
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    args = p.parse_args()
    for protocol in args.protocols:
        assemble(args.repo, args.checkpoint_dir, protocol, tuple(args.seeds),
                 args.repo / "artifacts" / f"oof_rnafm_{protocol}.npy")


if __name__ == "__main__":
    main()
