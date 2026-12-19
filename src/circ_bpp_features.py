"""Circular RNA ViennaRNA folding + OpenVaccine BPP matrix features.

Strictly sequence-only (no taxonomy, family, organism, or cluster).
Two complementary physical feature families missing from linear src/features.py:
  1. Circular RNA thermodynamics (`md.circ = 1` in ViennaRNA):
     - circ_mfe, circ_mfe_per_nt, circ_efe, circ_efe_per_nt, circ_mfe_minus_efe,
       circ_ensemble_defect, circ_paired_frac, circ_n_hairpin, circ_hairpin_per_100nt.
     - Circular-vs-linear differential (from cheap linear `mfe()`):
       circ_minus_lin_mfe, circ_minus_lin_mfe_per_nt, circ_minus_lin_paired_frac,
       circ_ss_hamming_diff (fraction of positions changing state on circularization).
  2. OpenVaccine-style base-pairing probability (`bpp`) positional statistics
     computed from the circular partition function matrix `fc.bpp()`:
     - p_unp (unpaired probability), p_max (top-1 pair prob), p_2nd (top-2 pair prob),
       p_gap (p_max - p_2nd), p_nb (fraction of partners > 0.01),
       p_ent (positional Shannon entropy), p_span (prob-weighted circular pair distance).
     - Aggregated globally (mean, std, q10, q50, q90) and across 5'/core/3' regions.

Cached automatically to `artifacts/struct_circ_bpp_<tag>.npy` with a sequence-hash
sidecar verification so train and unseen inference sets never collide.
"""

from __future__ import annotations

import hashlib
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd


def _seq_hash(seqs: list[str]) -> str:
    h = hashlib.sha256()
    for s in seqs:
        h.update(s.encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()[:12]


def _fold_circ_bpp_one(seq: str) -> list[float]:
    import RNA

    s = seq.upper().replace("T", "U")
    n = len(s)

    # 1. Circular fold + partition function + BPP matrix
    md = RNA.md()
    md.circ = 1
    fc = RNA.fold_compound(s, md)
    ss_c, mfe_c = fc.mfe()
    fc.exp_params_rescale(mfe_c)
    _, efe_c = fc.pf()
    ed_c = float(fc.ensemble_defect(ss_c))
    bpp_raw = fc.bpp()

    paired_c = sum(1 for ch in ss_c if ch != ".") / n
    hairpins_c = float(len(re.findall(r"\({2,}\.{3,}\){2,}", ss_c)))

    # 2. Cheap linear MFE for circular-vs-linear differential
    fc_l = RNA.fold_compound(s)
    ss_l, mfe_l = fc_l.mfe()
    paired_l = sum(1 for ch in ss_l if ch != ".") / n
    ss_diff = sum(1 for a, b in zip(ss_c, ss_l) if a != b) / n

    # 3. Build symmetric n x n float32 BPP matrix from ViennaRNA 1-indexed tuple-of-tuples
    B = np.asarray(bpp_raw, dtype=np.float32)[1:n + 1, 1:n + 1]
    B = B + B.T
    np.fill_diagonal(B, 0.0)

    # Positional profiles
    p_sum = np.clip(B.sum(axis=1), 0.0, 1.0)
    p_unp = np.clip(1.0 - p_sum, 0.0, 1.0)
    p_max = B.max(axis=1)
    if n >= 2:
        p_2nd = np.partition(B, n - 2, axis=1)[:, n - 2]
    else:
        p_2nd = np.zeros(n, dtype=np.float32)
    p_gap = p_max - p_2nd
    p_nb = (B > 0.01).mean(axis=1)

    # Positional Shannon entropy: -sum(p log2 p) - p_unp log2(p_unp)
    eps = np.float32(1e-12)
    B_safe = np.where(B > 1e-7, B, np.float32(1.0))
    ent_pair = -np.where(B > 1e-7, B * np.log2(B_safe), np.float32(0.0)).sum(axis=1)
    ent_unp = -np.where(p_unp > 1e-7, p_unp * np.log2(np.maximum(p_unp, eps)), np.float32(0.0))
    p_ent = ent_pair + ent_unp

    # Probability-weighted circular pairing distance normalized to [0, 1]
    idx = np.arange(n, dtype=np.float32)
    d_lin = np.abs(idx[:, None] - idx[None, :])
    d_circ = np.minimum(d_lin, float(n) - d_lin) / max(n * 0.5, 1.0)
    p_span = (B * d_circ).sum(axis=1) / np.maximum(p_sum, np.float32(1e-6))
    p_span = np.where(p_sum > 0.05, p_span, np.float32(0.0))

    feats: list[float] = [
        float(mfe_c),
        float(mfe_c / n),
        float(efe_c),
        float(efe_c / n),
        float(mfe_c - efe_c),
        ed_c,
        float(paired_c),
        hairpins_c,
        float(hairpins_c / n * 100.0),
        float(mfe_c - mfe_l),
        float((mfe_c - mfe_l) / n),
        float(paired_c - paired_l),
        float(ss_diff),
    ]

    # Global distributional stats for 6 main OpenVaccine positional profiles
    for prof in (p_unp, p_max, p_2nd, p_gap, p_ent, p_span):
        q10, q50, q90 = np.quantile(prof, [0.10, 0.50, 0.90])
        feats.extend([
            float(prof.mean()),
            float(prof.std()),
            float(q10),
            float(q50),
            float(q90),
        ])
    feats.extend([float(p_nb.mean()), float(p_nb.std())])

    # Regional (5' first 80 nt, core, 3' last 80 nt) + 3'-vs-5' contrasts
    w = min(80, n // 3)
    for prof in (p_unp, p_max, p_ent, p_span):
        m5 = float(prof[:w].mean())
        mm = float(prof[w:n - w].mean()) if n > 2 * w else float(prof.mean())
        m3 = float(prof[-w:].mean())
        feats.extend([m5, mm, m3, m3 - m5])

    return feats


def _feature_names() -> list[str]:
    names = [
        "circ_mfe", "circ_mfe_per_nt", "circ_efe", "circ_efe_per_nt",
        "circ_mfe_minus_efe", "circ_ensemble_defect", "circ_paired_frac",
        "circ_n_hairpin", "circ_hairpin_per_100nt",
        "circ_minus_lin_mfe", "circ_minus_lin_mfe_per_nt",
        "circ_minus_lin_paired_frac", "circ_ss_hamming_diff",
    ]
    for p in ("unp", "max", "2nd", "gap", "ent", "span"):
        for stat in ("mean", "std", "q10", "q50", "q90"):
            names.append(f"cbpp_{p}_{stat}")
    names.extend(["cbpp_nb_mean", "cbpp_nb_std"])
    for p in ("unp", "max", "ent", "span"):
        for reg in ("5p", "mid", "3p", "3p_minus_5p"):
            names.append(f"cbpp_{p}_{reg}")
    return names


CIRC_BPP_NAMES = _feature_names()


def build_circ_bpp_features(
    sequences: list[str],
    cache_dir: str = "artifacts",
    cache_tag: str | None = None,
    processes: int = 8,
) -> pd.DataFrame:
    """Compute (or load cached) circRNA + OpenVaccine BPP features."""
    tag = cache_tag or f"infer_{_seq_hash(sequences)}"
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"struct_circ_bpp_{tag}.npy")
    hash_path = os.path.join(cache_dir, f"struct_circ_bpp_{tag}.sha")
    sig = _seq_hash(sequences)

    if os.path.exists(cache_path) and os.path.exists(hash_path):
        if open(hash_path).read().strip() == sig:
            arr = np.load(cache_path)
            if arr.shape == (len(sequences), len(CIRC_BPP_NAMES)):
                print(f"  circ_bpp features loaded from {cache_path} ({arr.shape})", flush=True)
                return pd.DataFrame(arr, columns=CIRC_BPP_NAMES, dtype=np.float32)

    t0 = time.time()
    print(f"  computing circRNA + OpenVaccine BPP for {len(sequences)} seqs on {processes} cores ...", flush=True)
    with ProcessPoolExecutor(max_workers=processes) as ex:
        rows = list(ex.map(_fold_circ_bpp_one, sequences, chunksize=8))
    arr = np.asarray(rows, dtype=np.float32)
    np.save(cache_path, arr)
    with open(hash_path, "w") as fh:
        fh.write(sig)
    print(f"  circ_bpp computed {arr.shape} in {time.time() - t0:.1f}s -> {cache_path}", flush=True)
    return pd.DataFrame(arr, columns=CIRC_BPP_NAMES, dtype=np.float32)
