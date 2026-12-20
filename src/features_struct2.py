"""Base-pair-probability mining and circular folding — the two untested levers.

Two things this file does that `src/features.py` does not.

**1. It actually mines the bpp matrix.** `features.py` calls `fc.pf()`, builds the
full base-pair probability matrix, and then reduces it to five numbers (mean
unpaired probability, globally and over four fixed windows), throwing the rest
away. The matrix is the expensive part and it is already paid for. Here the same
matrix yields the per-position pairing profile — strongest partner, runner-up,
their margin, the entropy of the pairing distribution — the distribution of pair
*distances* (local hairpins against long-range architecture), positional bins,
and the least accessible window and where it sits. The Kaggle OpenVaccine
write-ups name exactly these as the single largest jump on an RNA property task;
our own pipeline has never measured them.

**2. It folds the molecule as a circle.** The assay is circRNA. Every published
IRES model, and every feature in `features.py`, folds the element as a linear
fragment, which is the wrong topology: in a circle the two ends are adjacent and
can pair with each other, so an element whose 5' end is locked against its 3' end
looks completely different. ViennaRNA supports it with one flag. The circular
energies, and above all the **circular-minus-linear differences**, are a feature
group nobody in this competition is likely to have, and they answer the judges'
question about the circular context with a number instead of a sentence.

Cost: two partition functions per sequence instead of one, but the aggregation is
numpy over a C-built matrix instead of a 10^6-iteration Python loop, so this file
is faster end to end than the five numbers in `features.py`. Cached the same way.

Sequence-only, like everything on the inference path: no taxonomy, no cluster.
"""

from __future__ import annotations

import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

CACHE_DIR = "artifacts"
N_BINS = 5
DIST_EDGES = (20, 50, 150)       # local hairpin / medium / long-range / global
ACC_WINDOWS = (15, 30)


# ------------------------------------------------------------- loop types

def _loop_fractions(ss: str) -> tuple[list[float], list[str]]:
    """Fraction of positions in each loop class of the MFE structure.

    Walks the pair table once. An unpaired position is classified by what
    encloses it and how many helices that enclosure contains: none is a hairpin,
    one is an interior loop or bulge, two or more is a multiloop, and no
    enclosure at all is the exterior loop. This is the 6-symbol annotation that
    bpRNA produces, reduced to fractions.
    """
    n = len(ss)
    pair = [-1] * n
    stack: list[int] = []
    for i, ch in enumerate(ss):
        if ch == "(":
            stack.append(i)
        elif ch == ")" and stack:
            j = stack.pop()
            pair[i], pair[j] = j, i

    counts = {"stem": 0, "hairpin": 0, "interior": 0, "multi": 0, "exterior": 0}
    # For each unpaired run, find the enclosing pair and count helices inside it.
    enclosing = [-1] * n
    stack = []
    for i, ch in enumerate(ss):
        if ch == "(":
            enclosing[i] = stack[-1] if stack else -1
            stack.append(i)
        elif ch == ")":
            if stack:
                stack.pop()
            enclosing[i] = stack[-1] if stack else -1
        else:
            enclosing[i] = stack[-1] if stack else -1

    # helices directly inside each pair
    inside: dict[int, int] = {}
    for i, ch in enumerate(ss):
        if ch == "(":
            parent = enclosing[i]
            inside[parent] = inside.get(parent, 0) + 1

    for i, ch in enumerate(ss):
        if ch != ".":
            counts["stem"] += 1
            continue
        parent = enclosing[i]
        if parent < 0:
            counts["exterior"] += 1
        else:
            k = inside.get(parent, 0)
            if k == 0:
                counts["hairpin"] += 1
            elif k == 1:
                counts["interior"] += 1
            else:
                counts["multi"] += 1

    # helix geometry
    stems, run = [], 0
    for ch in ss:
        if ch == "(":
            run += 1
        else:
            if run:
                stems.append(run)
            run = 0
    if run:
        stems.append(run)

    feats = [counts[k] / max(n, 1) for k in
             ("stem", "hairpin", "interior", "multi", "exterior")]
    feats += [float(max(stems) if stems else 0), float(len(stems)),
              float(np.mean(stems)) if stems else 0.0]
    names = ["lt_stem", "lt_hairpin", "lt_interior", "lt_multi", "lt_exterior",
             "lt_stem_max", "lt_stem_n", "lt_stem_mean"]
    return feats, names


# --------------------------------------------------------------- bpp mining

PROB_CUTOFF = 1e-5


def _bpp_matrix(fc, n: int) -> np.ndarray:
    """Symmetric n x n array of pair probabilities.

    Read as a sparse pair list, not as `fc.bpp()`. The matrix itself costs 60 ms,
    but converting its (n+1)^2 SWIG proxy floats into numpy costs 20-40 seconds
    on a 600-900 nt sequence — the same trap that makes the global partition
    function in `features.py` take 27 minutes over the training table. The pair
    list carries only the entries above `PROB_CUTOFF`, a few thousand of them,
    and arrives in 15 ms.
    """
    p = np.zeros((n, n), dtype=np.float64)
    pl = fc.plist_from_probs(PROB_CUTOFF)
    if not len(pl):
        return p
    ii = np.fromiter((e.i for e in pl), dtype=np.int32, count=len(pl))
    jj = np.fromiter((e.j for e in pl), dtype=np.int32, count=len(pl))
    pp = np.fromiter((e.p for e in pl), dtype=np.float64, count=len(pl))
    keep = (ii >= 1) & (jj >= 1) & (ii <= n) & (jj <= n) & (pp > 0)
    ii, jj, pp = ii[keep] - 1, jj[keep] - 1, pp[keep]
    p[ii, jj] = pp
    p[jj, ii] = pp
    return p


def _profile_stats(v: np.ndarray, tag: str) -> tuple[list[float], list[str]]:
    q = np.percentile(v, [10, 50, 90]) if v.size else np.zeros(3)
    feats = [float(v.mean()) if v.size else 0.0,
             float(v.std()) if v.size else 0.0,
             float(q[0]), float(q[1]), float(q[2])]
    names = [f"{tag}_mean", f"{tag}_std", f"{tag}_p10", f"{tag}_p50", f"{tag}_p90"]
    return feats, names


def _bpp_features(p: np.ndarray, tag: str) -> tuple[list[float], list[str]]:
    n = p.shape[0]
    feats: list[float] = []
    names: list[str] = []

    paired = p.sum(axis=1)
    punp = np.clip(1.0 - paired, 0.0, 1.0)
    srt = np.sort(p, axis=1)
    pmax = srt[:, -1] if n else np.zeros(0)
    p2nd = srt[:, -2] if n > 1 else np.zeros(n)
    margin = pmax - p2nd
    with np.errstate(divide="ignore", invalid="ignore"):
        pp = np.where(p > 0, p, 1.0)
        ent = -(np.where(p > 0, p * np.log2(pp), 0.0)).sum(axis=1)

    for v, sub in ((punp, "punp"), (pmax, "pmax"), (p2nd, "p2nd"),
                   (margin, "pmargin"), (ent, "pent")):
        f, nm = _profile_stats(v, f"{tag}_{sub}")
        feats += f
        names += nm

    # positional bins of the two most informative profiles
    edges = [round(i * n / N_BINS) for i in range(N_BINS + 1)]
    for b in range(N_BINS):
        seg_u = punp[edges[b]:edges[b + 1]]
        seg_p = pmax[edges[b]:edges[b + 1]]
        feats += [float(seg_u.mean()) if seg_u.size else 0.0,
                  float(seg_p.mean()) if seg_p.size else 0.0]
        names += [f"{tag}_punp_b{b}", f"{tag}_pmax_b{b}"]

    # pair-distance architecture: local hairpins versus long-range contacts
    idx = np.arange(n)
    dist = np.abs(idx[:, None] - idx[None, :])
    total = p.sum()
    if total > 0:
        feats.append(float((p * dist).sum() / total))
        lo = 0
        for hi in DIST_EDGES:
            band = p[(dist >= lo) & (dist < hi)].sum() / total
            feats.append(float(band))
            names.append(f"{tag}_pdist_{lo}_{hi}")
            lo = hi
        feats.append(float(p[dist >= lo].sum() / total))
        names.append(f"{tag}_pdist_{lo}_inf")
        names.insert(len(names) - len(DIST_EDGES) - 1, f"{tag}_pdist_mean")
    else:
        feats += [0.0] * (len(DIST_EDGES) + 2)
        names += [f"{tag}_pdist_mean"] + \
                 [f"{tag}_pdist_{a}_{b}" for a, b in
                  zip((0,) + DIST_EDGES, DIST_EDGES)] + [f"{tag}_pdist_{DIST_EDGES[-1]}_inf"]

    # accessibility: the least open window, and where along the element it sits
    for w in ACC_WINDOWS:
        if n >= w:
            ker = np.convolve(punp, np.ones(w) / w, mode="valid")
            feats += [float(ker.min()), float(ker.max()),
                      float(np.argmin(ker)) / max(len(ker) - 1, 1)]
        else:
            feats += [float(punp.mean()) if n else 0.0,
                      float(punp.mean()) if n else 0.0, 0.0]
        names += [f"{tag}_acc{w}_min", f"{tag}_acc{w}_max", f"{tag}_acc{w}_argmin_rel"]

    return feats, names


# ------------------------------------------------------------------ per row

def _row(seq: str) -> tuple[list[float], list[str]]:
    import RNA

    s = seq.upper().replace("T", "U")
    n = len(s)
    feats: list[float] = []
    names: list[str] = []

    # linear
    fc = RNA.fold_compound(s)
    ss, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    _, efe_lin = fc.pf()
    p_lin = _bpp_matrix(fc, n)
    f, nm = _bpp_features(p_lin, "lin")
    feats += f
    names += nm
    f, nm = _loop_fractions(ss)
    feats += f
    names += nm

    # circular — the topology the assay actually uses
    md = RNA.md()
    md.circ = 1
    fcc = RNA.fold_compound(s, md)
    ssc, mfec = fcc.mfe()
    fcc.exp_params_rescale(mfec)
    _, efe_circ = fcc.pf()
    p_circ = _bpp_matrix(fcc, n)
    f, nm = _bpp_features(p_circ, "circ")
    feats += f
    names += nm
    f, nm = _loop_fractions(ssc)
    feats += [x for x in f]
    names += [x.replace("lt_", "ltc_") for x in nm]

    # what the circle changes — the comparison is the point
    punp_lin = np.clip(1.0 - p_lin.sum(axis=1), 0.0, 1.0)
    punp_circ = np.clip(1.0 - p_circ.sum(axis=1), 0.0, 1.0)
    d = punp_circ - punp_lin
    end = max(n // 10, 1)
    feats += [
        float(mfec), float(mfec) / n, float(efe_circ), float(efe_circ) / n,
        float(mfec - mfe), float(mfec - mfe) / n, float(efe_circ - efe_lin),
        float(d.mean()), float(np.abs(d).mean()), float(d.std()),
        float(d[:end].mean()), float(d[-end:].mean()),
        float(np.mean(ss != ssc) if len(ss) == len(ssc) else 0.0),
    ]
    names += ["circ_mfe", "circ_mfe_nt", "circ_efe", "circ_efe_nt",
              "circ_minus_lin_mfe", "circ_minus_lin_mfe_nt", "circ_minus_lin_efe",
              "circ_dpunp_mean", "circ_dpunp_absmean", "circ_dpunp_std",
              "circ_dpunp_5p", "circ_dpunp_3p", "circ_struct_change"]
    return feats, names


def _row_feats(seq: str) -> list[float]:
    return _row(seq)[0]


def struct2_names(example: str = "ACGU" * 60) -> list[str]:
    return _row(example)[1]


def build_struct2_features(seqs: list[str], cache_tag: str = "train",
                           processes: int = 11) -> pd.DataFrame:
    """Build and cache. Folding is O(n^3) and the lengths run 300-1000 nt, so a
    1000-nt sequence costs ~28 s against ~3 s for a 350-nt one. Handing the work
    out in file order leaves one worker chewing a long tail while the rest idle;
    longest-first scheduling with a chunk of one keeps every core busy to the
    end and is worth about a third of the wall clock here."""
    names = struct2_names()
    cache = f"{CACHE_DIR}/struct2_{cache_tag}.npy"
    if os.path.exists(cache):
        arr = np.load(cache)
        if arr.shape == (len(seqs), len(names)):
            print(f"  struct2 features loaded from {cache}")
            return pd.DataFrame(arr, columns=names)
        print(f"  cache {cache} has wrong shape {arr.shape}; recomputing")
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    with Pool(processes) as pool:
        done = pool.map(_row_feats, [seqs[i] for i in order], chunksize=1)
    rows: list[list[float]] = [None] * len(seqs)      # type: ignore[list-item]
    for pos, i in enumerate(order):
        rows[i] = done[pos]
    arr = np.asarray(rows, dtype=np.float32)
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.save(cache, arr)
    print(f"  struct2 features     {arr.shape[1]:5d}")
    return pd.DataFrame(arr, columns=names)
