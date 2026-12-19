"""Single source of truth for cell types, scoring constants and CV protocols.

AGENTS.md rule 3: the cell type is a parameter, never a hard-coded trio. Every
module imports CELLS from here and loops over it; nothing assumes len == 3.
If the bonus task adds a fourth cell type, extend CELLS and derive its kappa and
R_hi with `derive_constants`, and the rest of the pipeline follows.

AGENTS.md rules 4 and 6: a result is two numbers and a seed count. Both CV
protocols live here so every branch uses the same splits.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- cell types

CELLS: tuple[str, ...] = ("mtubes", "tcell", "hepa")

#: Every unordered pair, in a stable order. Block 4 averages over these.
PAIRS: tuple[tuple[str, str], ...] = tuple(combinations(CELLS, 2))

# ----------------------------------------------------------- block weighting
# Block totals are fixed by the leaflet for the three published cell types.
# Per-cell weight is the total divided by however many cell types there are,
# so adding a fourth redistributes rather than inflating the maximum.

BLOCK_TOTALS: dict[str, float] = {
    "block1": 21.0,  # IRES prediction accuracy, average precision vs pi_c
    "block2": 18.0,  # activity rank, Spearman on true actives
    "block3": 15.0,  # activity magnitude, log2 RMSE on true actives
    "block4": 21.0,  # cell-type discrimination, Spearman of pairwise deltas
}


def per_cell_weight(block: str, cells: tuple[str, ...] = CELLS) -> float:
    """Points one cell type contributes to a per-cell block."""
    return BLOCK_TOTALS[block] / len(cells)


# -------------------------------------------------------- leaflet constants
# Verbatim from Submission/scoring_leaflet.pdf. KAPPA was independently
# recomputed from the training actives and matches to four decimals.

R_LO: float = 0.1247  # experimental-noise floor, shared across cell types
R_HI: dict[str, float] = {"mtubes": 0.4911, "tcell": 0.6976, "hepa": 0.3858}
KAPPA: dict[str, float] = {"mtubes": 0.8518, "tcell": 1.0658, "hepa": 0.6422}


def derive_constants(df: pd.DataFrame, cell: str) -> dict[str, float]:
    """kappa and a training-set stand-in for R_hi, for a cell type we have no
    leaflet constants for (the bonus task's fourth type).

    kappa is the mean log2 activity of the training actives, which is how the
    leaflet defines it. The R_hi stand-in is the RMSE of that constant predictor
    on the same actives; on the published three it comes out ~35% above the
    leaflet value, because the benchmark is tighter than the training split by
    construction. Treat it as an upper bound, not as the real R_hi.
    """
    y = df[f"log2_{cell}"].to_numpy(dtype=float)
    act = y[np.isfinite(y) & (y > 0)]
    if act.size == 0:
        raise ValueError(f"no active rows for {cell}")
    kappa = float(act.mean())
    return {"kappa": kappa, "r_hi_train": float(np.sqrt(np.mean((act - kappa) ** 2)))}


# ------------------------------------------------------------- CV protocols

SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
N_FOLDS: int = 5

#: Families that get their own leave-one-family-out fold, most-populous first.
#: Picornaviridae is required by AGENTS.md rule 4; the rest keep the folds from
#: being one giant fold plus scraps.
HELD_OUT_FAMILIES: tuple[str, ...] = ("Picornaviridae",)


# Fold construction lives in cv.py (lane S2) and is materialised once into
# artifacts/folds.npz. Re-exported here so older callers keep working; new code
# should use cv.load_folds, which also verifies the row order.
from cv import (  # noqa: E402,F401
    HELD_OUT_FAMILIES, PROTOCOLS, as_splits, cluster_fold_ids, family_fold_ids,
    load_folds, lofo_fold_ids,
)


def cluster_folds(df, n_folds: int = N_FOLDS):
    """Deprecated: use cv.load_folds(protocol="cluster")."""
    return as_splits(cluster_fold_ids(df, n_folds))


def family_folds(df, n_folds: int = N_FOLDS):
    """Deprecated, and misnamed: this is the `lofo` protocol, not `family`.

    Under `lofo` only the held-out families get a fold of their own and the rest
    is split by cluster, so 40 of 63 families still straddle folds. The `family`
    protocol in cv.py is family-disjoint throughout. Our published 19.07 was
    measured here, i.e. under the weaker of the two.
    """
    return as_splits(lofo_fold_ids(df, HELD_OUT_FAMILIES, n_folds))
