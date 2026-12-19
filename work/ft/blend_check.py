"""Reproduce M4's claimed blend gain, exactly and from the files in artifacts/.

The claim this script exists to let somebody else check, without trusting M4:

    family protocol, base = branch A, w = 0.40  ->  20.83 / 75

What the blend is, precisely
----------------------------
Both matrices are 1686 x 3 of **log2** predictions, in the folds.npz row order,
column order (mtubes, tcell, hepa). They are *not* on the same scale: branch A is
calibrated to kappa and has a small spread among actives, the fine-tuned RNA-FM
head writes standardized-ish output. Mixing them raw would be dominated by
whichever has the larger variance, so each column is scale-matched first:

    z_X[:, c] = (X[:, c] - mean(X[:, c])) / std(X[:, c])          (over finite rows)
    z_mix     = (1 - w) * z_A + w * z_M4
    blend     = z_mix * std(A[:, c]) + mean(A[:, c])

i.e. mix in z-space and map back onto **branch A's own location and scale**, so
the blend stays calibrated the way branch A was and block 3 is not disturbed by
the mixing. Blocks 1, 2 and 4 are rank-based and are unaffected by that last
affine step; it matters only for block 3 and for the file being a drop-in
replacement for branch A.

NaNs: the hepa column is missing for 88 training rows. Those stay NaN in the
output, exactly as the contract and the validator require.

Usage
-----
    .venv/bin/python work/ft/blend_check.py                 # sweep w, both protocols
    .venv/bin/python work/ft/blend_check.py --write 0.40    # write the family blend
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from config import CELLS, KAPPA  # noqa: E402
from scoring import score  # noqa: E402

# base = branch A, the model of record. The base is the **5-seed mean** of
# branch A's OOF, not a single seed: that is what scores 35.84 cluster / 19.05
# family, and those are the numbers the gain below is quoted against. Blending
# against seed 42 alone reproduces the same *shape* but a different baseline
# (35.52 / 18.09), so get this right or the gain will not match.
BASE_SEEDS = (42, 43, 44, 45, 46)
M4 = {"cluster": "artifacts/oof_rnafm_v2_cluster.npy",
      "family": "artifacts/oof_rnafm_v2_family.npy"}


def base_matrix(protocol: str) -> np.ndarray:
    return np.nanmean(np.stack([np.load(ROOT / f"artifacts/oof_{protocol}_seed{s}.npy")
                                for s in BASE_SEEDS]), axis=0)


def zmatch(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return z(a), z(b), and (mean, std) of a, column by column, ignoring NaN."""
    za, zb = np.full_like(a, np.nan), np.full_like(b, np.nan)
    stats = np.zeros((a.shape[1], 2))
    for c in range(a.shape[1]):
        m = np.isfinite(a[:, c]) & np.isfinite(b[:, c])
        mu, sd = a[m, c].mean(), a[m, c].std()
        stats[c] = (mu, sd)
        za[m, c] = (a[m, c] - mu) / sd
        zb[m, c] = (b[m, c] - b[m, c].mean()) / b[m, c].std()
    return za, zb, stats


def blend(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    za, zb, stats = zmatch(a, b)
    out = (1.0 - w) * za + w * zb
    for c in range(a.shape[1]):
        out[:, c] = out[:, c] * stats[c, 1] + stats[c, 0]
    out[~np.isfinite(a)] = np.nan
    return out


def score_matrix(df: pd.DataFrame, arr: np.ndarray) -> dict:
    sub = df[["guid"]].copy()
    for i, c in enumerate(CELLS):
        v = np.array(arr[:, i], dtype=float)
        v[~np.isfinite(v)] = 0.0
        sub[f"rel_{c}"] = np.power(2.0, np.clip(v, -30, 30))
    truth = df[["guid"] + [f"log2_{c}" for c in CELLS]]
    return score(sub, truth)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--write", type=float, default=None,
                   help="write artifacts/oof_blendA_rnafm_<protocol>.npy at this w")
    args = p.parse_args()

    df = pd.read_csv(ROOT / "Data/WinOmicsHack_YP_IRES_train.tsv", sep="\t")
    for protocol in ("cluster", "family"):
        a = base_matrix(protocol)
        b = np.load(ROOT / M4[protocol])
        print(f"\n=== {protocol}: base = branch A, {len(BASE_SEEDS)}-seed mean "
              f"+ M4 {M4[protocol]} ===")
        print(f"{'w':>5} {'B1':>7} {'B2':>7} {'B3':>7} {'B4':>7} {'total':>8}")
        for w in (0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 1.0):
            s = score_matrix(df, blend(a, b, w))
            print(f"{w:5.2f} {s['block1']:7.2f} {s['block2']:7.2f} "
                  f"{s['block3']:7.2f} {s['block4']:7.2f} {s['total']:8.2f}")
        if args.write is not None:
            out = ROOT / "artifacts" / f"oof_blendA_rnafm_{protocol}.npy"
            np.save(out, blend(a, b, args.write))
            print(f"wrote {out} at w={args.write}")


if __name__ == "__main__":
    main()
