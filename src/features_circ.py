"""Circular-context structure features.

`src/features.py` folds every sequence with `RNA.fold_compound(s)` and no model details,
which is **linear** folding. The assay is circRNA. A circle has no free ends, so the 5' and 3'
regions of the insert sit next to each other and can pair with one another — exactly the
region our strongest linear features (the 120-nt end windows) look at. Whether that changes
the predicted structure enough to matter is an empirical question, and this module is how we
answer it.

Two groups of columns:

* `circ_*` — the same quantities as the linear block, computed with `md.circ = 1`.
* `d_*` — circular minus linear. These are the informative ones: the linear values are
  already in the model, so a circular feature only adds something to the extent that it
  *differs*.

`open_frac` from the linear block is deliberately not reproduced here: it is exactly half of
`paired_frac` (verified, residual 0 across all 1686 rows), so it carries no information.

The cache stores a fingerprint of the ordered sequences, which the linear cache does not. A
matching row count is not evidence that a cache belongs to the data it is paired with.
"""
from __future__ import annotations

import hashlib
import os
import re

import numpy as np
import pandas as pd

try:
    import RNA
except ImportError as exc:  # pragma: no cover
    raise SystemExit("ViennaRNA is required: see environment.yml") from exc

CIRC_NAMES = [
    "circ_mfe", "circ_mfe_per_nt", "circ_paired_frac", "circ_n_hairpin",
    "circ_efe", "circ_efe_per_nt", "circ_mfe_minus_efe",
    "circ_punp_mean", "circ_punp_5p60", "circ_punp_3p60", "circ_ensemble_defect",
]
DELTA_NAMES = [
    "d_mfe_per_nt", "d_paired_frac", "d_efe_per_nt", "d_punp_mean",
    "d_punp_5p60", "d_punp_3p60", "d_ensemble_defect", "d_n_hairpin",
]
NAMES = CIRC_NAMES + DELTA_NAMES
HAIRPIN = re.compile(r"\({2,}\.{3,}\){2,}")


def fingerprint(seqs: list[str]) -> str:
    h = hashlib.sha256()
    for s in seqs:
        h.update(s.encode())
        h.update(b"\x00")
    return h.hexdigest()


def _unpaired(fc, n: int) -> np.ndarray:
    """Per-nucleotide probability of being unpaired, from the pair-probability matrix."""
    bpp = fc.bpp()
    p = np.ones(n)
    for i in range(1, n + 1):
        tot = 0.0
        for j in range(1, n + 1):
            if i == j:
                continue
            a, b = (i, j) if i < j else (j, i)
            tot += bpp[a][b]
        p[i - 1] = max(0.0, 1.0 - tot)
    return p


def _fold(s: str, circular: bool) -> dict:
    n = len(s)
    if circular:
        md = RNA.md()
        md.circ = 1
        fc = RNA.fold_compound(s, md)
    else:
        fc = RNA.fold_compound(s)
    ss, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    _, efe = fc.pf()
    p = _unpaired(fc, n)
    return {
        "mfe": mfe,
        "mfe_per_nt": mfe / n,
        "paired_frac": sum(1 for ch in ss if ch != ".") / n,
        "n_hairpin": float(len(HAIRPIN.findall(ss))),
        "efe": efe,
        "efe_per_nt": efe / n,
        "mfe_minus_efe": mfe - efe,
        "punp_mean": float(p.mean()),
        "punp_5p60": float(p[:60].mean()),
        "punp_3p60": float(p[-60:].mean()),
        "ensemble_defect": float(fc.ensemble_defect(ss)),
    }


# Column order of the linear cache written by src/features.py.
LINEAR_ORDER = ["mfe", "mfe_per_nt", "paired_frac", "n_hairpin", "open_frac",
                "efe", "efe_per_nt", "mfe_minus_efe", "punp_mean",
                "punp_5p60", "punp_5p100", "punp_3p60", "punp_3p100",
                "ensemble_defect"]


def _one(s: str, lin: dict | None = None) -> list[float]:
    c = _fold(s, circular=True)
    if lin is None:
        lin = _fold(s, circular=False)
    row = [c[k.removeprefix("circ_")] for k in CIRC_NAMES]
    row += [
        c["mfe_per_nt"] - lin["mfe_per_nt"],
        c["paired_frac"] - lin["paired_frac"],
        c["efe_per_nt"] - lin["efe_per_nt"],
        c["punp_mean"] - lin["punp_mean"],
        c["punp_5p60"] - lin["punp_5p60"],
        c["punp_3p60"] - lin["punp_3p60"],
        c["ensemble_defect"] - lin["ensemble_defect"],
        c["n_hairpin"] - lin["n_hairpin"],
    ]
    return row


def build_circ(seqs: list[str], cache: str = "artifacts/struct_circ.npz",
               linear_cache: str = "artifacts/struct_train_pf.npy") -> pd.DataFrame:
    """Circular + delta structure block, cached against a fingerprint of the sequences."""
    fp = fingerprint(seqs)
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        if str(z["fingerprint"]) == fp and z["X"].shape == (len(seqs), len(NAMES)):
            print(f"  circular structure loaded from {cache}")
            return pd.DataFrame(z["X"], columns=NAMES)
        print(f"  {cache} does not match these sequences — recomputing")

    # Reuse the linear block rather than refolding it: halves the cost. The linear cache has
    # no fingerprint of its own, so this trusts row order — the same assumption the rest of
    # the pipeline already makes, and the reason this module writes one.
    linear = None
    if linear_cache and os.path.exists(linear_cache):
        arr = np.load(linear_cache)
        if arr.shape == (len(seqs), len(LINEAR_ORDER)):
            linear = [dict(zip(LINEAR_ORDER, r)) for r in arr]
            print(f"  linear block reused from {linear_cache}")

    rows = []
    for i, s in enumerate(seqs):
        rows.append(_one(s, linear[i] if linear is not None else None))
        if (i + 1) % 100 == 0:
            print(f"  folded {i + 1}/{len(seqs)}", flush=True)
    X = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(X).all():
        raise ValueError("circular structure block contains non-finite values")
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, X=X, fingerprint=np.array(fp))
        print(f"  cached to {cache}")
    return pd.DataFrame(X, columns=NAMES)


def main() -> None:
    df = pd.read_csv("Data/WinOmicsHack_YP_IRES_train.tsv", sep="\t")
    X = build_circ(df.sequence.tolist())
    print(f"\n{X.shape[0]} rows x {X.shape[1]} columns")
    print(X.describe().T[["mean", "std", "min", "max"]].to_string())


if __name__ == "__main__":
    main()
