"""3'-end high-resolution profile and backsplice-junction feature block.

Strictly sequence-only (300-1000 nt ACGT string). Addresses two gaps in
`src/features.py`:
  1. High-resolution 3'-terminus (last 100 nt in five 20-nt bins, plus last-50
     contrasts and 3'-proximal PPT / upstream-ATG geometry). Gritsenko et al.
     (2017) found the strongest positional signal ~50 nt upstream of the AUG
     (our 3'-terminus), which the existing 120-nt `tail` k-mer window blurs.
  2. Circular backsplice-junction features: sequence properties across the
     wrap-around join `s[-20:] + s[:20]`, spanning pyrimidine-tract creation
     across the join, and 5'-to-3' antiparallel base-pairing complementarity
     (circularization panhandle propensity).
"""

from __future__ import annotations

import re

import numpy as np

PREFIX = "end3_"

_PYR8 = re.compile(r"[CT]{8,}")
_CCT2 = re.compile(r"(?:CCT){2,}")
_ATG = re.compile(r"ATG")
_KOZAK_ATG = re.compile(r"[AG][ACGT]{2}ATGG")

# Base-pairing score matrix (WC = 1.0, G:U wobble = 0.5) over A=0, C=1, G=2, T=3
_PAIR_SCORE = np.array([
    [0.0, 0.0, 0.0, 1.0],  # A-T
    [0.0, 0.0, 1.0, 0.0],  # C-G
    [0.0, 1.0, 0.0, 0.5],  # G-C, G-T
    [1.0, 0.0, 0.5, 0.0],  # T-A, T-G
], dtype=np.float32)

_CODE = np.full(256, 0, dtype=np.int8)
for _i, _b in enumerate("ACGT"):
    _CODE[ord(_b)] = _i


def _longest_run(s: str, chars: str) -> float:
    best = cur = 0
    for ch in s:
        if ch in chars:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return float(best)


def _panhandle_scores(s: str, arm: int = 40, win: int = 12) -> tuple[float, float]:
    """Max and mean antiparallel base-pairing complementarity between 5' and 3' ends."""
    a5 = _CODE[np.frombuffer(s[:arm].encode("ascii"), dtype=np.uint8)]
    a3 = _CODE[np.frombuffer(s[-arm:][::-1].encode("ascii"), dtype=np.uint8)]
    m = _PAIR_SCORE[a5[:, None], a3[None, :]]  # (arm, arm)
    # Anti-diagonals / diagonals of m correspond to ungapped antiparallel alignments
    # between 5' and reversed 3' arms.
    best_win = 0.0
    best_diag = 0.0
    L5, L3 = m.shape
    for offset in range(-(L5 - win), L3 - win + 1):
        d = np.diagonal(m, offset=offset)
        if d.size >= win:
            # Sliding window sum of length `win` along this alignment
            cs = np.concatenate([[0.0], np.cumsum(d)])
            wmax = float((cs[win:] - cs[:-win]).max()) / win
            if wmax > best_win:
                best_win = wmax
        if d.size >= 6:
            dm = float(d.mean())
            if dm > best_diag:
                best_diag = dm
    return best_win, best_diag


def column_names() -> list[str]:
    names: list[str] = []
    # Five 20-nt bins over the last 100 nt: bin0=[-100:-80] ... bin4=[-20:]
    for b in range(5):
        for stat in ("pyr", "gc", "t", "runCT"):
            names.append(f"{PREFIX}bin{b}_{stat}")
    # Last 50 nt summary, contrasts, and 3'-proximal PPT / ATG geometry
    names += [
        f"{PREFIX}last50_pyr",
        f"{PREFIX}last50_gc",
        f"{PREFIX}last50_t",
        f"{PREFIX}last50_c",
        f"{PREFIX}last50_runCT",
        f"{PREFIX}last50_atg_n",
        f"{PREFIX}last100_kozak_atg_n",
        f"{PREFIX}delta50_glob_pyr",
        f"{PREFIX}delta50_glob_gc",
        f"{PREFIX}delta50_prev50_pyr",
        f"{PREFIX}dist_last_pyr8_frac",
        f"{PREFIX}dist_last_atg_frac",
    ]
    # Backsplice-junction (wrap-around s[-20:] + s[:20]) + 5'-3' panhandle
    names += [
        f"{PREFIX}junc_pyr",
        f"{PREFIX}junc_gc",
        f"{PREFIX}junc_runCT",
        f"{PREFIX}junc_runCT_gain",
        f"{PREFIX}junc_runT",
        f"{PREFIX}junc_atg_n",
        f"{PREFIX}junc_cct2_n",
        f"{PREFIX}junc_pyr8_n",
        f"{PREFIX}panhandle_max12",
        f"{PREFIX}panhandle_diag_max",
    ]
    return names


def end3_junction_features(seqs: list[str]) -> tuple[np.ndarray, list[str]]:
    """Compute 3'-terminus and backsplice-junction features. Returns (X, names)."""
    names = column_names()
    rows = np.zeros((len(seqs), len(names)), dtype=np.float32)

    for r, raw_s in enumerate(seqs):
        s = raw_s.upper().replace("U", "T")
        n = max(len(s), 1)
        f: list[float] = []

        glob_pyr = (s.count("C") + s.count("T")) / n
        glob_gc = (s.count("G") + s.count("C")) / n

        # 1. Five 20-nt bins over the last 100 nt
        tail100 = s[-100:] if n >= 100 else s.rjust(100, "A")
        for b in range(5):
            seg = tail100[b * 20:(b + 1) * 20]
            L = max(len(seg), 1)
            f += [
                (seg.count("C") + seg.count("T")) / L,
                (seg.count("G") + seg.count("C")) / L,
                seg.count("T") / L,
                _longest_run(seg, "CT"),
            ]

        # 2. Last 50 nt, contrasts, and 3'-proximal geometry
        last50 = s[-50:]
        prev50 = s[-100:-50] if n >= 100 else s[:max(n - 50, 1)]
        l50 = max(len(last50), 1)
        p50 = max(len(prev50), 1)
        l50_pyr = (last50.count("C") + last50.count("T")) / l50
        l50_gc = (last50.count("G") + last50.count("C")) / l50
        p50_pyr = (prev50.count("C") + prev50.count("T")) / p50

        pyr8_ends = [m.end() for m in _PYR8.finditer(s)]
        dist_pyr8 = float(n - pyr8_ends[-1]) / n if pyr8_ends else 1.0
        atg_starts = [m.start() for m in _ATG.finditer(s)]
        dist_atg = float(n - atg_starts[-1]) / n if atg_starts else 1.0

        f += [
            l50_pyr,
            l50_gc,
            last50.count("T") / l50,
            last50.count("C") / l50,
            _longest_run(last50, "CT"),
            float(len(_ATG.findall(last50))),
            float(len(_KOZAK_ATG.findall(tail100))),
            l50_pyr - glob_pyr,
            l50_gc - glob_gc,
            l50_pyr - p50_pyr,
            dist_pyr8,
            dist_atg,
        ]

        # 3. Backsplice-junction wrap-around window s[-20:] + s[:20]
        tail20 = s[-20:]
        head20 = s[:20]
        junc = tail20 + head20
        jl = max(len(junc), 1)
        j_runCT = _longest_run(junc, "CT")
        j_gain = j_runCT - max(_longest_run(tail20, "CT"), _longest_run(head20, "CT"))
        pan_w, pan_d = _panhandle_scores(s)

        f += [
            (junc.count("C") + junc.count("T")) / jl,
            (junc.count("G") + junc.count("C")) / jl,
            j_runCT,
            j_gain,
            _longest_run(junc, "T"),
            float(len(_ATG.findall(junc))),
            float(len(_CCT2.findall(junc))),
            float(len(_PYR8.findall(junc))),
            pan_w,
            pan_d,
        ]

        rows[r] = f

    return rows, names


if __name__ == "__main__":
    import time
    import pandas as pd

    df = pd.read_csv("Data/WinOmicsHack_YP_IRES_train.tsv", sep="\t")
    t0 = time.time()
    X, nm = end3_junction_features(df.sequence.tolist())
    print(f"{X.shape[1]} columns on {X.shape[0]} rows in {time.time() - t0:.2f}s")
    assert np.isfinite(X).all(), "non-finite value in 3'-end/junction block"
    for i, name in enumerate(nm[:10]):
        print(f"  {name:28s} mean {X[:, i].mean():8.4f} sd {X[:, i].std():8.4f}")
