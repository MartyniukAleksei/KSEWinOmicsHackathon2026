"""A local, background-normalised window grid.

The argument, in one line: we already count run_T, run_C, run_CT, T{5,}, C{3,},
ATG and GC *globally*, and a functional IRES element is a sub-segment, so over a
300-1000 nt insert a global fraction dilutes the signal in proportion to length.
The same quantities measured in 20-nt windows and aggregated by *maximum* match
the biology ("one good element somewhere is enough") and are length-invariant.

Each quantity is emitted twice:

  raw          max over windows, mean of the top 3, fraction of windows above a
               threshold, fractional position of the argmax, and the ratio of
               the window maximum to the same quantity measured globally.
  log(O/E)     the same aggregates divided by what the *same sequence's own
               first-order (dinucleotide) Markov background* produces, i.e. a
               GC-matched control computed per feature rather than by a
               cross-sequence regression. This is the normalisation the report
               argues matters more than any new motif; absolute composition is
               simultaneously a real predictor and a channel for memorising
               genomic location.

The expected value comes from Markov surrogates drawn from the sequence's own
transition matrix, seeded deterministically from the sequence itself, so the
block is reproducible and needs no cache to be stable.

Everything is a function of a 300-1000 nt ACGT string alone.
"""

from __future__ import annotations

import re
import zlib

import numpy as np

PREFIX = "loc_"

WINDOW = 20
STEP = 10
#: Surrogates per sequence for the dinucleotide background. Five stabilises
#: window-maximum expectations in ~5s on 1686 sequences (<1s at inference).
N_SURROGATE = 5
EPS = 1e-3

_BASES = "ACGT"
_CODE = np.full(256, 0, dtype=np.int8)
for _i, _b in enumerate(_BASES):
    _CODE[ord(_b)] = _i

#: name, kind, threshold for the "fraction of windows above" aggregate.
#: kind "frac"  -> mean of a per-base indicator inside the window
#: kind "run"   -> longest run of the given characters inside the window
#: kind "regex" -> number of match starts falling inside the window
QUANTITIES: tuple[tuple[str, str, object, float], ...] = (
    ("pyr",   "frac",  "CT",        0.70),
    ("gc",    "frac",  "GC",        0.65),
    ("runT",  "run",   "T",         5.0),
    ("runC",  "run",   "C",         4.0),
    ("runCT", "run",   "CT",        12.0),
    ("t5",    "regex", r"T{5,}",    1.0),
    ("c3",    "regex", r"C{3,}",    1.0),
    ("cct2",  "regex", r"(?:CCT){2,}", 1.0),
    ("atg",   "regex", r"ATG",      1.0),
    ("pyr8",  "regex", r"[CT]{8,}", 1.0),
)

_RX = {nm: re.compile(spec) for nm, kind, spec, _t in QUANTITIES if kind == "regex"}

AGGREGATES = ("max", "top3", "fabove", "argmax", "ratio")
#: Which aggregates also get a log(observed/expected) twin. argmax is a position,
#: so a ratio of positions means nothing; ratio is already relative to the global
#: value, so normalising it twice would be noise.
NORMALISED = ("max", "top3", "fabove")


def _encode(s: str) -> np.ndarray:
    return _CODE[np.frombuffer(s.encode("ascii"), dtype=np.uint8)]


def _window_starts(n: int) -> np.ndarray:
    if n <= WINDOW:
        return np.zeros(1, dtype=int)
    return np.arange(0, n - WINDOW + 1, STEP)


def _longest_run_windows(mask: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Longest run of True inside each window, vectorised over windows."""
    n = len(mask)
    best = np.zeros(len(starts), dtype=np.float32)
    cur = np.zeros(len(starts), dtype=np.float32)
    for j in range(WINDOW):
        idx = starts + j
        valid = idx < n
        b = np.where(valid, mask[np.minimum(idx, n - 1)], False)
        cur = (cur + 1.0) * b
        np.maximum(best, cur, out=best)
    return best


def _quantity_windows(seq: str, code: np.ndarray, starts: np.ndarray
                      ) -> dict[str, tuple[np.ndarray, float]]:
    """Per-window values and the global value, for every quantity."""
    n = len(seq)
    out: dict[str, tuple[np.ndarray, float]] = {}
    for nm, kind, spec, _thr in QUANTITIES:
        if kind == "frac":
            mask = np.isin(code, [_BASES.index(c) for c in spec])
            csum = np.concatenate([[0.0], np.cumsum(mask, dtype=np.float64)])
            ends = np.minimum(starts + WINDOW, n)
            vals = (csum[ends] - csum[starts]) / np.maximum(ends - starts, 1)
            glob = float(mask.mean())
        elif kind == "run":
            mask = np.isin(code, [_BASES.index(c) for c in spec])
            vals = _longest_run_windows(mask, starts)
            # Global longest run, same definition.
            best = cur = 0
            for b in mask:
                cur = cur + 1 if b else 0
                best = max(best, cur)
            glob = float(best)
        else:
            pos = np.array([m.start() for m in _RX[nm].finditer(seq)], dtype=int)
            hit = np.zeros(n, dtype=np.float64)
            if pos.size:
                np.add.at(hit, pos, 1.0)
            csum = np.concatenate([[0.0], np.cumsum(hit)])
            ends = np.minimum(starts + WINDOW, n)
            vals = csum[ends] - csum[starts]
            glob = float(pos.size) * (WINDOW / max(n, 1))
        out[nm] = (np.asarray(vals, dtype=np.float64), glob)
    return out


def _aggregate(vals: np.ndarray, glob: float, thr: float) -> dict[str, float]:
    w = len(vals)
    order = np.argsort(vals)[::-1]
    top3 = float(vals[order[:min(3, w)]].mean())
    vmax = float(vals[order[0]])
    return {
        "max": vmax,
        "top3": top3,
        "fabove": float((vals >= thr).mean()),
        "argmax": float(int(np.argmax(vals)) / max(w - 1, 1)),
        "ratio": vmax / (abs(glob) + EPS),
    }


def _surrogate(code: np.ndarray, rng: np.random.Generator) -> str:
    """A sequence of the same length drawn from this sequence's own first-order
    Markov chain, i.e. its dinucleotide composition preserved in expectation."""
    n = len(code)
    trans = np.zeros((4, 4), dtype=np.float64)
    np.add.at(trans, (code[:-1], code[1:]), 1.0)
    rowsum = trans.sum(axis=1, keepdims=True)
    uniform = np.bincount(code, minlength=4).astype(np.float64)
    uniform = uniform / max(uniform.sum(), 1.0)
    trans = np.where(rowsum > 0, trans / np.maximum(rowsum, 1.0), uniform)
    out = np.empty(n, dtype=np.int8)
    out[0] = code[0]
    u = rng.random(n)
    cdf = np.cumsum(trans, axis=1)
    cdf[:, -1] = 1.0
    for i in range(1, n):
        out[i] = min(int(np.searchsorted(cdf[out[i - 1]], u[i])), 3)
    return "".join(_BASES[c] for c in out)


def _row(raw_seq: str) -> list[float]:
    seq = raw_seq.upper().replace("U", "T")
    code = _encode(seq)
    starts = _window_starts(len(seq))
    obs = _quantity_windows(seq, code, starts)

    exp: dict[str, dict[str, float]] = {nm: {a: 0.0 for a in NORMALISED}
                                       for nm, *_ in QUANTITIES}
    # Deterministic per sequence: no global RNG state, no cache needed.
    seed = int(zlib.crc32(seq.encode("ascii")))  # stable across processes
    rng = np.random.default_rng(seed)
    for _ in range(N_SURROGATE):
        sur = _surrogate(code, rng)
        sq = _quantity_windows(sur, _encode(sur), starts)
        for nm, _kind, _spec, thr in QUANTITIES:
            agg = _aggregate(*sq[nm], thr)
            for a in NORMALISED:
                exp[nm][a] += agg[a] / N_SURROGATE

    f: list[float] = []
    for nm, _kind, _spec, thr in QUANTITIES:
        agg = _aggregate(*obs[nm], thr)
        f += [agg[a] for a in AGGREGATES]
        f += [float(np.log2((agg[a] + EPS) / (exp[nm][a] + EPS)))
              for a in NORMALISED]
    return f


def column_names() -> list[str]:
    names = []
    for nm, *_ in QUANTITIES:
        names += [f"{PREFIX}{nm}_{a}" for a in AGGREGATES]
        names += [f"{PREFIX}{nm}_{a}_loe" for a in NORMALISED]
    return names


def local_grid(seqs: list[str], processes: int = 8) -> tuple[np.ndarray, list[str]]:
    from multiprocessing import Pool

    if processes > 1 and len(seqs) > 64:
        with Pool(processes) as pool:
            rows = pool.map(_row, seqs, chunksize=16)
    else:
        rows = [_row(s) for s in seqs]
    return np.asarray(rows, dtype=np.float32), column_names()


if __name__ == "__main__":
    import time

    import pandas as pd

    df = pd.read_csv("Data/WinOmicsHack_YP_IRES_train.tsv", sep="\t")
    t0 = time.time()
    X, nm = local_grid(df.sequence.tolist())
    print(f"{X.shape[1]} columns on {X.shape[0]} rows in {time.time() - t0:.1f}s")
    assert X.shape[1] == len(nm)
    assert np.isfinite(X).all(), "non-finite value in the local grid"
    for i, name in enumerate(nm):
        col = X[:, i]
        print(f"  {name:28s} mean {col.mean():9.4f} sd {col.std():8.4f}")
