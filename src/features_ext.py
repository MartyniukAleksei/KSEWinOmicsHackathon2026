"""Extended sequence-only features for the single-cell-type specialist (bonus).

Why this file exists
--------------------
`src/features.py` describes a sequence with 2117 numbers that are, with the
exception of 14 global ViennaRNA values, **position-blind**: a k-mer frequency
over the whole element, or over a fixed 120-nt window at either end. IRES
activity is not position-blind. The picornaviral type I/II signature is a
geometry — a polypyrimidine tract followed, 10-25 nt downstream, by an AUG —
and the thing that distinguishes a working element from a dead one is often
*where* its stable domain sits, not how much structure it has in total.

So every group here is either positional or geometric, and all of it is
computable from the sequence alone (the benchmark carries only guid and
sequence). Nothing reads `family`, `taxonomy`, `organism` or `cluster`.

Groups
  posk     trinucleotide composition in five equal bins along the element
  win      local folding energy in 80-nt windows, step 40: where the structure is
  ends     5' and 3' proximal folding, at three depths
  ytract   polypyrimidine tract geometry and its spacing to the nearest AUG
  aug      AUG and ORF statistics
  comp     entropies, skews, repeats, windowed GC and pyrimidine content

Cost: one RNA.fold per window on sequences of 300-1000 nt, so about 20 folds of
80 nt per sequence plus three short ones. Minutes for the whole training table
on eight cores, against ~14 minutes for the global partition function in
`features.py`, and the result is cached the same way.
"""

from __future__ import annotations

import os
import re
from functools import partial
from multiprocessing import Pool

import numpy as np
import pandas as pd

CACHE_DIR = "artifacts"

WIN_LEN = 80
WIN_STEP = 40
N_BINS = 5
BASES = "ACGT"
_TRI = [a + b + c for a in BASES for b in BASES for c in BASES]
_TRI_IDX = {t: i for i, t in enumerate(_TRI)}

_Y_TRACT = re.compile(r"[CT]{6,}")
_STOPS = ("TAA", "TAG", "TGA")


# ------------------------------------------------------------ positional k-mers

def positional_tri(seq: str) -> tuple[list[float], list[str]]:
    """Trinucleotide frequencies inside five equal bins, 5' to 3'."""
    n = len(seq)
    edges = [round(i * n / N_BINS) for i in range(N_BINS + 1)]
    feats: list[float] = []
    for b in range(N_BINS):
        sub = seq[edges[b]:edges[b + 1]]
        acc = np.zeros(64, dtype=np.float64)
        for i in range(len(sub) - 2):
            j = _TRI_IDX.get(sub[i:i + 3])
            if j is not None:
                acc[j] += 1.0
        tot = acc.sum()
        if tot > 0:
            acc /= tot
        feats += acc.tolist()
    names = [f"posk_b{b}_{t}" for b in range(N_BINS) for t in _TRI]
    return feats, names


# ------------------------------------------------------------- local structure

def _fold_mfe_per_nt(seq: str) -> float:
    import RNA
    if len(seq) < 10:
        return 0.0
    _, mfe = RNA.fold(seq.replace("T", "U"))
    return float(mfe) / len(seq)


def window_structure(seq: str) -> tuple[list[float], list[str]]:
    """Where along the element the stable structure sits.

    A single global MFE cannot tell a tightly folded 5' domain from an
    element that is uniformly mushy; the picornaviral domains are local.
    """
    n = len(seq)
    starts = list(range(0, max(n - WIN_LEN, 0) + 1, WIN_STEP))
    vals = np.array([_fold_mfe_per_nt(seq[s:s + WIN_LEN]) for s in starts],
                    dtype=np.float64)
    if vals.size == 0:
        vals = np.array([_fold_mfe_per_nt(seq)], dtype=np.float64)
    rel = np.array(starts, dtype=np.float64) / max(n - WIN_LEN, 1) if starts else np.array([0.0])
    third = max(len(vals) // 3, 1)
    feats = [
        float(vals.min()), float(vals.max()), float(vals.mean()), float(vals.std()),
        float(np.percentile(vals, 10)), float(np.percentile(vals, 90)),
        float(rel[int(np.argmin(vals))]),                     # where the most stable window is
        float((vals < -0.35).mean()),                         # fraction of strongly folded windows
        float(vals[:third].mean()), float(vals[-third:].mean()),
        float(vals[:third].mean() - vals[-third:].mean()),     # 5' vs 3' structure contrast
        float(len(vals)),
    ]
    names = ["win_min", "win_max", "win_mean", "win_std", "win_p10", "win_p90",
             "win_argmin_rel", "win_frac_strong", "win_mean_5p3rd",
             "win_mean_3p3rd", "win_contrast", "win_n"]
    return feats, names


def terminal_structure(seq: str) -> tuple[list[float], list[str]]:
    """Folding of the two ends at three depths — the 3' end is where the
    ribosome has to land, and a locked 3' end is a known failure mode."""
    feats, names = [], []
    for depth in (50, 100, 150):
        feats.append(_fold_mfe_per_nt(seq[:depth]))
        names.append(f"end_5p{depth}_mfe_nt")
        feats.append(_fold_mfe_per_nt(seq[-depth:]))
        names.append(f"end_3p{depth}_mfe_nt")
    return feats, names


# ------------------------------------------------------------ tract geometry

def ytract_geometry(seq: str) -> tuple[list[float], list[str]]:
    """Polypyrimidine tract position, and its spacing to the nearest downstream AUG.

    The type I/II signature is a Yn tract roughly 10-25 nt upstream of an AUG,
    which is a *distance*, not a composition. Composition features cannot see it.
    """
    n = max(len(seq), 1)
    hits = [(m.start(), m.end(), m.end() - m.start()) for m in _Y_TRACT.finditer(seq)]
    augs = [m.start() for m in re.finditer("ATG", seq)]

    if hits:
        s, e, ln = max(hits, key=lambda h: h[2])
        best_len = float(ln)
        start_rel = s / n
        dist_3p = float(n - e)
        downstream = [a - e for a in augs if a >= e]
        gap = float(min(downstream)) if downstream else -1.0
        n_signature = float(sum(
            1 for (hs, he, hl) in hits
            for a in augs
            if 10 <= a - he <= 25
        ))
    else:
        best_len, start_rel, dist_3p, gap, n_signature = 0.0, -1.0, -1.0, -1.0, 0.0

    feats = [best_len, start_rel, dist_3p, gap, n_signature,
             float(len(hits)), float(sum(h[2] for h in hits)) / n]
    names = ["yt_len", "yt_start_rel", "yt_dist_3p", "yt_gap_to_aug",
             "yt_signature_n", "yt_count", "yt_cov"]
    return feats, names


def aug_features(seq: str) -> tuple[list[float], list[str]]:
    n = max(len(seq), 1)
    augs = [m.start() for m in re.finditer("ATG", seq)]
    last100 = sum(1 for a in augs if a >= n - 100)
    dist_last = float(n - augs[-1]) if augs else -1.0
    # longest stop-free stretch in each frame, as a crude ORF proxy
    best_orf = 0
    for frame in range(3):
        run = 0
        for i in range(frame, n - 2, 3):
            if seq[i:i + 3] in _STOPS:
                run = 0
            else:
                run += 1
                best_orf = max(best_orf, run)
    feats = [float(len(augs)), 1000.0 * len(augs) / n, float(last100), dist_last,
             float(best_orf * 3), float(best_orf * 3) / n]
    names = ["aug_n", "aug_dens", "aug_last100", "aug_dist_3p",
             "orf_free_nt", "orf_free_frac"]
    return feats, names


# ------------------------------------------------------- composition detail

def _entropy(counts: np.ndarray) -> float:
    tot = counts.sum()
    if tot <= 0:
        return 0.0
    p = counts[counts > 0] / tot
    return float(-(p * np.log2(p)).sum())


def composition_detail(seq: str) -> tuple[list[float], list[str]]:
    n = max(len(seq), 1)
    c1 = np.array([seq.count(b) for b in BASES], dtype=np.float64)
    c2 = np.zeros(16)
    for i in range(n - 1):
        a, b = BASES.find(seq[i]), BASES.find(seq[i + 1])
        if a >= 0 and b >= 0:
            c2[a * 4 + b] += 1
    c3 = np.zeros(64)
    for i in range(n - 2):
        j = _TRI_IDX.get(seq[i:i + 3])
        if j is not None:
            c3[j] += 1

    g, c, a, t = (seq.count(x) for x in "GCAT")
    cg = seq.count("CG")
    cpg_oe = (cg * n / (c * g)) if c and g else 0.0
    quarter = max(n // 4, 1)
    feats = [
        _entropy(c1), _entropy(c2), _entropy(c3),
        cpg_oe,
        (g - c) / (g + c) if (g + c) else 0.0,
        (a - t) / (a + t) if (a + t) else 0.0,
        (seq[:100].count("G") + seq[:100].count("C")) / min(n, 100),
        (seq[-100:].count("G") + seq[-100:].count("C")) / min(n, 100),
        (seq[-50:].count("C") + seq[-50:].count("T")) / min(n, 50),
        (seq[:50].count("C") + seq[:50].count("T")) / min(n, 50),
        float(len(re.findall(r"(?:CT){3,}", seq))),
        float(len(re.findall(r"(?:GC){3,}", seq))),
    ]
    names = ["ent_1mer", "ent_2mer", "ent_3mer", "cpg_oe", "gc_skew", "at_skew",
             "gc_first100", "gc_last100", "y_last50", "y_first50",
             "rep_CT", "rep_GC"]
    # pyrimidine content per quarter: a coarse positional ITAF-binding proxy
    for q in range(4):
        sub = seq[q * quarter:(q + 1) * quarter]
        d = max(len(sub), 1)
        feats.append((sub.count("C") + sub.count("T")) / d)
        names.append(f"y_q{q}")
    return feats, names


# ------------------------------------------------------------------ assembly

def _row(seq: str) -> tuple[list[float], list[str]]:
    s = seq.upper().replace("U", "T")
    feats: list[float] = []
    names: list[str] = []
    for fn in (positional_tri, window_structure, terminal_structure,
               ytract_geometry, aug_features, composition_detail):
        f, nm = fn(s)
        feats += f
        names += nm
    return feats, names


def _row_feats(seq: str) -> list[float]:
    return _row(seq)[0]


def ext_feature_names(example: str = "ACGT" * 100) -> list[str]:
    return _row(example)[1]


def build_ext_features(seqs: list[str], cache_tag: str = "train",
                       processes: int = 8) -> pd.DataFrame:
    """Extended features, cached on disk exactly like the structure block."""
    names = ext_feature_names()
    cache = f"{CACHE_DIR}/ext_{cache_tag}.npy"
    if os.path.exists(cache):
        arr = np.load(cache)
        if arr.shape == (len(seqs), len(names)):
            print(f"  ext features loaded from {cache}")
            return pd.DataFrame(arr, columns=names)
        print(f"  cache {cache} has wrong shape {arr.shape}; recomputing")
    with Pool(processes) as pool:
        rows = pool.map(_row_feats, seqs, chunksize=8)
    arr = np.asarray(rows, dtype=np.float32)
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.save(cache, arr)
    print(f"  ext features        {arr.shape[1]:5d}")
    return pd.DataFrame(arr, columns=names)
