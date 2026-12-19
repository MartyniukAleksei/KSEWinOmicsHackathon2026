"""Replica of the official Winter Omics IRES scorer (scoring_leaflet.pdf).

The official eval_scripts/scoring.py was not shipped with the repository, so this
is our reconstruction from the leaflet formulas. Every judgement call the leaflet
leaves open is listed in ASSUMPTIONS below and is easy to flip.

Blocks:
  1 IRES prediction accuracy   21   average precision vs pi_c, split per cell
  2 Activity rank              18   Spearman on true actives, split per cell
  3 Activity magnitude         15   log2 RMSE on true actives, split per cell
  4 Cell-type discrimination   21   Spearman of pairwise log2 deltas
  total automatic             75
Per-cell weights are the block total over len(CELLS), so a fourth cell type
redistributes the points instead of inflating the maximum.

Run the self-test:  .venv/bin/python src/scoring.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from config import (  # noqa: E402
    BLOCK_TOTALS, CELLS, KAPPA, PAIRS, R_HI, R_LO, per_cell_weight,
)

# CELLS, PAIRS and the constants live in config.py — AGENTS.md rule 3, the cell
# type is a parameter. Nothing below assumes there are exactly three of them.
__all__ = ["score", "CELLS", "PAIRS", "R_HI", "R_LO", "KAPPA", "ASSUMPTIONS"]

ASSUMPTIONS = """
1. Rows whose true activity is missing for a cell type are dropped from that
   cell type's blocks 1-3, and from any block 4 pair that needs it.
2. An undefined Spearman (constant input on either side, or fewer than 2 points)
   scores 0, not NaN. This is the harshest reading and the safest to optimise against.
3. Block 1 feeds the raw predicted ratio to average_precision_score. Any strictly
   increasing transform leaves AP unchanged, so predicting log2 instead is equivalent.
4. pi_c is computed on the evaluated set itself, as the leaflet defines it.
5. Block 4 averages the pair Spearmans with equal weight, each pair computed
   on the rows where both cell types are measured.
"""


def _clip01(x: float) -> float:
    if not np.isfinite(x):
        return 0.0
    return float(min(max(x, 0.0), 1.0))


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman that returns 0.0 instead of NaN (assumption 2)."""
    if len(a) < 2:
        return 0.0
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return 0.0
    rho = spearmanr(a, b).statistic
    return 0.0 if not np.isfinite(rho) else float(rho)


def score(pred: pd.DataFrame, truth: pd.DataFrame, verbose: bool = False) -> dict:
    """Score a submission.

    pred  : guid + one rel_<cell> column per CELLS entry (strictly positive, finite)
    truth : guid + rel_* or log2_* for the same guids (NaN where unmeasured)
    """
    pred = pred.set_index("guid")
    truth = truth.set_index("guid")
    missing = set(truth.index) - set(pred.index)
    if missing:
        raise ValueError(f"{len(missing)} benchmark guids absent from submission")
    pred = pred.loc[truth.index]

    # Validate the submission exactly as log2 scoring requires.
    for c in CELLS:
        v = pred[f"rel_{c}"].to_numpy(dtype=float)
        if not np.all(np.isfinite(v)):
            raise ValueError(f"rel_{c} contains non-finite values")
        if np.any(v <= 0):
            raise ValueError(f"rel_{c} contains non-positive values; log2 undefined")

    yhat = {c: np.log2(pred[f"rel_{c}"].to_numpy(dtype=float)) for c in CELLS}
    y = {}
    for c in CELLS:
        if f"log2_{c}" in truth.columns:
            y[c] = truth[f"log2_{c}"].to_numpy(dtype=float)
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                y[c] = np.log2(truth[f"rel_{c}"].to_numpy(dtype=float))

    out: dict = {"per_cell": {}, "per_pair": {}}
    s1 = s2 = s3 = 0.0

    for c in CELLS:
        m = np.isfinite(y[c])
        yt, yp = y[c][m], yhat[c][m]
        labels = (yt > 0).astype(int)
        cell: dict = {"n_evaluated": int(m.sum()), "n_active": int(labels.sum())}

        # Block 1: average precision, rescaled against the trivial baseline pi_c.
        if labels.sum() == 0 or labels.sum() == len(labels):
            ap, pi, b1 = float("nan"), float("nan"), 0.0
        else:
            pi = float(labels.mean())
            ap = float(average_precision_score(labels, yp))
            b1 = per_cell_weight("block1") * _clip01((ap - pi) / (1.0 - pi))
        cell.update(pi=pi, average_precision=ap, block1=b1)

        # Blocks 2 and 3 are computed only on the truly active elements.
        act = labels.astype(bool)
        ya, yha = yt[act], yp[act]
        rho = _safe_spearman(yha, ya)
        b2 = per_cell_weight("block2") * _clip01(rho)
        if len(ya) == 0:
            rmse, b3 = float("nan"), 0.0
        else:
            rmse = float(np.sqrt(np.mean((yha - ya) ** 2)))
            b3 = per_cell_weight("block3") * _clip01(
                (R_HI[c] - rmse) / (R_HI[c] - R_LO))
        cell.update(spearman_active=rho, block2=b2, rmse_active=rmse, block3=b3)

        out["per_cell"][c] = cell
        s1 += b1
        s2 += b2
        s3 += b3

    # Block 4: ranking of the pairwise differences, over all benchmark elements.
    rhos = []
    for a, b in PAIRS:
        m = np.isfinite(y[a]) & np.isfinite(y[b])
        d_true = y[a][m] - y[b][m]
        d_pred = yhat[a][m] - yhat[b][m]
        rho = _safe_spearman(d_pred, d_true)
        out["per_pair"][f"{a}-{b}"] = {"n": int(m.sum()), "spearman": rho}
        rhos.append(rho)
    s4 = BLOCK_TOTALS["block4"] * _clip01(float(np.mean(rhos)))

    out.update(block1=s1, block2=s2, block3=s3, block4=s4, total=s1 + s2 + s3 + s4)

    if verbose:
        names = ("IRES prediction accuracy", "activity rank",
                 "activity magnitude", "cell-type discrimination")
        for i, (val, nm) in enumerate(zip((s1, s2, s3, s4), names), start=1):
            cap = BLOCK_TOTALS[f"block{i}"]
            print(f"Block {i} {nm:28s} {val:6.3f} / {cap:.0f}")
        print(f"TOTAL automatic {'':28s} {out['total']:6.3f} / {sum(BLOCK_TOTALS.values()):.0f}")
    return out


def _self_test() -> None:
    """Sanity checks on the real training table used as a stand-in benchmark."""
    truth = pd.read_csv("Data/WinOmicsHack_YP_IRES_train.tsv", sep="\t")
    truth = truth[["guid"] + [f"log2_{c}" for c in CELLS]]
    rng = np.random.default_rng(0)

    def as_pred(frame: pd.DataFrame) -> pd.DataFrame:
        return frame[["guid"] + [f"rel_{c}" for c in CELLS]]

    print("=" * 70)
    print("CASE A: perfect prediction (expect 75/75)")
    print("=" * 70)
    perfect = truth.copy()
    for c in CELLS:
        # Unmeasured rows need some positive placeholder; they are dropped anyway.
        perfect[f"rel_{c}"] = np.power(2.0, perfect[f"log2_{c}"].fillna(0.0))
    score(as_pred(perfect), truth, verbose=True)

    print()
    print("=" * 70)
    print("CASE B: constant kappa per cell type (expect 0 on blocks 1, 2, 3, 4)")
    print("=" * 70)
    const = truth[["guid"]].copy()
    for c in CELLS:
        const[f"rel_{c}"] = 2.0 ** KAPPA[c]
    r = score(as_pred(const), truth, verbose=True)
    for c in CELLS:
        print(f"  {c:7s} RMSE on actives = {r['per_cell'][c]['rmse_active']:.4f} "
              f"(leaflet R_hi = {R_HI[c]})")

    print()
    print("=" * 70)
    print("CASE C: random prediction (expect near 0)")
    print("=" * 70)
    rnd = truth[["guid"]].copy()
    for c in CELLS:
        rnd[f"rel_{c}"] = 2.0 ** rng.normal(0, 1, len(rnd))
    score(as_pred(rnd), truth, verbose=True)

    print()
    print("=" * 70)
    print("CASE D: true values plus noise, sigma = 0.5 log2 units")
    print("=" * 70)
    noisy = truth.copy()
    for c in CELLS:
        noisy[f"rel_{c}"] = 2.0 ** (noisy[f"log2_{c}"].fillna(0.0)
                                    + rng.normal(0, 0.5, len(noisy)))
    score(as_pred(noisy), truth, verbose=True)

    print()
    print("=" * 70)
    print("CASE E: cell-type-blind — the same value for every cell type")
    print("=" * 70)
    blind = truth.copy()
    shared = truth[[f"log2_{c}" for c in CELLS]].mean(axis=1, skipna=True)
    for c in CELLS:
        blind[f"rel_{c}"] = 2.0 ** shared.fillna(0.0)
    r = score(as_pred(blind), truth, verbose=True)
    print("  -> block 4 collapses because every predicted delta is exactly 0.")
    print(ASSUMPTIONS)


if __name__ == "__main__":
    _self_test()
