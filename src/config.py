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
from sklearn.model_selection import GroupKFold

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


def cluster_folds(df: pd.DataFrame, n_folds: int = N_FOLDS) -> list:
    """GroupKFold on sequence-identity cluster.

    Caution, and the reason rule 4 asks for the family protocol too: 1686
    sequences fall into 1522 clusters, 1.11 per cluster, so this is close to a
    random split and will flatter you.
    """
    idx = np.arange(len(df))
    return list(GroupKFold(n_splits=n_folds).split(idx, groups=df.cluster.to_numpy()))


def family_folds(df: pd.DataFrame,
                 held_out: tuple[str, ...] = HELD_OUT_FAMILIES,
                 n_folds: int = N_FOLDS) -> list:
    """Leave-one-family-out for the named families, grouped folds for the rest.

    Each held-out family becomes one fold on its own, so a model that has
    learned "this family looks like this" cannot carry that across the split.
    Everything else, unannotated rows included, is split by GroupKFold on
    cluster into the remaining folds.
    """
    fam = df.family.fillna("__unannotated__").to_numpy()
    idx = np.arange(len(df))
    folds = []
    taken = np.zeros(len(df), dtype=bool)

    for f in held_out:
        m = fam == f
        if m.sum() == 0:
            continue
        folds.append((idx[~m], idx[m]))
        taken |= m

    rest = idx[~taken]
    if rest.size:
        k = max(2, n_folds - len(folds))
        sub = GroupKFold(n_splits=k).split(rest, groups=df.cluster.to_numpy()[rest])
        for tr, va in sub:
            folds.append((np.concatenate([rest[tr], idx[taken]]), rest[va]))
    return folds


PROTOCOLS = {"cluster": cluster_folds, "family": family_folds}
