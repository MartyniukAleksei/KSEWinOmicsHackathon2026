"""Sequence-only features.

Everything here is computable from the sequence alone, because the benchmark
submission carries only guid and sequence. The taxonomy columns in the training
table are NOT usable as features; using them would be a leak.

Feature groups
  kmer       k=1..5 composition, globally and in the 5' / 3' windows
  motif      ITAF and IRES motif counts drawn from the IRES literature
  structure  ViennaRNA MFE, ensemble energy and accessibility (cached on disk)
"""

from __future__ import annotations

import os
import re
from functools import partial
from multiprocessing import Pool

import numpy as np
import pandas as pd

CACHE_DIR = "artifacts"

# ---------------------------------------------------------------- k-mers

def _kmer_matrix(seqs: list[str], k: int) -> tuple[np.ndarray, list[str]]:
    """Length-normalised counts of every k-mer. Dense, since 4^k <= 1024."""
    bases = "ACGT"
    idx = {b: i for i, b in enumerate(bases)}
    n_feat = 4 ** k
    out = np.zeros((len(seqs), n_feat), dtype=np.float32)
    for r, s in enumerate(seqs):
        if len(s) < k:
            continue
        codes = [idx.get(ch, -1) for ch in s]
        acc = np.zeros(n_feat, dtype=np.float32)
        for i in range(len(s) - k + 1):
            v = 0
            ok = True
            for j in range(k):
                c = codes[i + j]
                if c < 0:
                    ok = False
                    break
                v = v * 4 + c
            if ok:
                acc[v] += 1.0
        total = acc.sum()
        if total > 0:
            acc /= total
        out[r] = acc
    names = []
    for v in range(n_feat):
        s, x = "", v
        for _ in range(k):
            s = bases[x % 4] + s
            x //= 4
        names.append(f"k{k}_{s}")
    return out, names


def kmer_features(seqs: list[str], kmax: int = 5, tag: str = "glob"):
    mats, names = [], []
    for k in range(1, kmax + 1):
        m, nm = _kmer_matrix(seqs, k)
        mats.append(m)
        names += [f"{tag}_{x}" for x in nm]
    return np.hstack(mats), names


# ---------------------------------------------------------------- motifs
# DNA alphabet (T, not U). Sources: IRESpy / DeepIRES feature analyses and the
# classical ITAF literature. Treat the cell-type attributions as hypotheses.
MOTIFS: dict[str, str] = {
    "pyrimidine_tract_8":  r"[CT]{8,}",
    "pyrimidine_tract_12": r"[CT]{12,}",
    "polyU_5":             r"T{5,}",
    "polyU_8":             r"T{8,}",
    "polyC_3":             r"C{3,}",
    "polyA_5":             r"A{5,}",
    "polyG_4":             r"G{4,}",
    "ptb_TCTT":            r"TCTT",
    "ptb_TTCT":            r"TTCT",
    "ptb_CTCTCT":          r"CTCTCT",
    "ptb_YTCTY":           r"[CT]TCT[CT]",
    "hnrnpa1_UAGGGA":      r"TAGGG[AT]",
    "pcbp_CCCrep":         r"(?:CCC[ACGT]{0,3}){2,}",
    "mbnl_YGCY":           r"[CT]GC[CT]",
    "celf_TGTTT":          r"TGTT[TG]",
    "rbfox_GCATG":         r"GCATG",
    "hnrnpl_CACA":         r"(?:CA){3,}",
    "au_rich_ATTTA":       r"ATTTA",
    "drach_m6a":           r"[AGT][AG]AC[ACT]",
    "gtx_18S":             r"CCGGCGGG[TA]",
    "yn_xm_aug":           r"[CT]{8,10}[ACGT]{15,25}ATG",
    "atg":                 r"ATG",
    "stop_any":            r"T(?:AA|AG|GA)",
}
_COMPILED = {k: re.compile(v) for k, v in MOTIFS.items()}


def _longest_run(s: str, chars: str) -> int:
    best = cur = 0
    for ch in s:
        if ch in chars:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def motif_features(seqs: list[str]):
    names: list[str] = []
    rows = []
    for s in seqs:
        n = max(len(s), 1)
        f: list[float] = []
        nm: list[str] = []
        for key, rx in _COMPILED.items():
            hits = rx.findall(s)
            f += [len(hits), 1000.0 * len(hits) / n]
            nm += [f"m_{key}_n", f"m_{key}_dens"]
        # Composition and run statistics.
        for b in "ACGT":
            f.append(s.count(b) / n)
            nm.append(f"comp_{b}")
        f += [
            (s.count("G") + s.count("C")) / n,
            (s.count("C") + s.count("T")) / n,
            _longest_run(s, "T"),
            _longest_run(s, "C"),
            _longest_run(s, "CT"),
            _longest_run(s, "G"),
            _longest_run(s, "GC"),
            float(n),
            float(np.log2(n)),
        ]
        nm += ["gc", "pyrimidine", "run_T", "run_C", "run_CT", "run_G",
               "run_GC", "length", "log_length"]
        rows.append(f)
        if not names:
            names = nm
    return np.asarray(rows, dtype=np.float32), names


# ---------------------------------------------------------------- structure

def _fold_one(seq: str, do_pf: bool = True) -> list[float]:
    import RNA

    s = seq.upper().replace("T", "U")
    n = len(s)
    fc = RNA.fold_compound(s)
    ss, mfe = fc.mfe()
    paired = sum(1 for ch in ss if ch != ".") / n
    hairpins = len(re.findall(r"\({2,}\.{3,}\){2,}", ss))
    feats = [mfe, mfe / n, paired, float(hairpins), float(ss.count("(")) / n]
    if do_pf:
        fc.exp_params_rescale(mfe)
        _, efe = fc.pf()
        bpp = fc.bpp()
        punp = np.ones(n + 1)
        for i in range(1, n + 1):
            tot = 0.0
            for j in range(1, n + 1):
                a, b = (i, j) if i < j else (j, i)
                if a != b:
                    tot += bpp[a][b]
            punp[i] = max(0.0, 1.0 - tot)
        p = punp[1:]
        feats += [
            efe, efe / n, mfe - efe,
            float(p.mean()),
            float(p[:60].mean()), float(p[:100].mean()),
            float(p[-60:].mean()), float(p[-100:].mean()),
            float(fc.ensemble_defect(ss)),
        ]
    return feats


STRUCT_NAMES_MFE = ["mfe", "mfe_per_nt", "paired_frac", "n_hairpin", "open_frac"]
STRUCT_NAMES_PF = ["efe", "efe_per_nt", "mfe_minus_efe", "punp_mean",
                   "punp_5p60", "punp_5p100", "punp_3p60", "punp_3p100",
                   "ensemble_defect"]


def structure_features(seqs: list[str], do_pf: bool = True,
                       cache: str | None = None, processes: int = 8):
    names = STRUCT_NAMES_MFE + (STRUCT_NAMES_PF if do_pf else [])
    if cache and os.path.exists(cache):
        arr = np.load(cache)
        if arr.shape == (len(seqs), len(names)):
            print(f"  structure features loaded from {cache}")
            return arr, names
        print(f"  cache {cache} has wrong shape {arr.shape}; recomputing")
    with Pool(processes) as pool:
        rows = pool.map(partial(_fold_one, do_pf=do_pf), seqs, chunksize=8)
    arr = np.asarray(rows, dtype=np.float32)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.save(cache, arr)
    return arr, names


# ---------------------------------------------------------------- assembly

def build_features(seqs: list[str], use_structure: bool = True,
                   do_pf: bool = True, cache_tag: str = "train") -> pd.DataFrame:
    """Full sequence-only feature matrix."""
    blocks, names = [], []

    g, n = kmer_features(seqs, kmax=5, tag="glob")
    blocks.append(g)
    names += n
    print(f"  global k-mers      {g.shape[1]:5d}")

    head = [s[:120] for s in seqs]
    tail = [s[-120:] for s in seqs]
    for sub, tag in ((head, "head"), (tail, "tail")):
        m, nm = kmer_features(sub, kmax=4, tag=tag)
        blocks.append(m)
        names += nm
    print(f"  5' / 3' k-mers     {blocks[-1].shape[1] * 2:5d}")

    m, nm = motif_features(seqs)
    blocks.append(m)
    names += nm
    print(f"  motif / composition{m.shape[1]:5d}")

    if use_structure:
        cache = f"{CACHE_DIR}/struct_{cache_tag}_{'pf' if do_pf else 'mfe'}.npy"
        s, nm = structure_features(seqs, do_pf=do_pf, cache=cache)
        blocks.append(s)
        names += nm
        print(f"  structure          {s.shape[1]:5d}")

    X = np.hstack(blocks)
    df = pd.DataFrame(X, columns=names)
    df = df.loc[:, ~df.columns.duplicated()]
    print(f"  TOTAL              {df.shape[1]:5d} features")
    return df
