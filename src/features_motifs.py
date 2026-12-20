"""Tier-A motifs aimed at the hepatocyte axis.

`src/features.py` is frozen — shipped boosters depend on its column order — so
this is a separate block, gated behind its own flag in `src/branch_newfeat.py`
and scored on its own.

Three motif families, chosen because each has a *measured* effect on internal
initiation rather than an expression-derived guess, and because all three point
the same way: towards hepatocytes, the only cell type the family-disjoint
protocol can certify.

  (CCT){2,} / (CCT){3,}   The (CCU)n repeat inside a polypyrimidine tract, the
                          one ITAF motif with a measured effect on PTB-dependent
                          internal ribosome entry (Genes Dev 19:1556). PTBP1 is
                          ~3.6x higher in liver than in skeletal muscle and ~4x
                          higher than in CD8 T cells.
  ACACTCC                 The miR-122 seed match. Counted over the whole insert
                          *and* over the first 60 nt, because the mapped HCV
                          sites S1 (nt 22-28) and S2 (nt 38-43) are 5'-proximal
                          and the mechanism is positional, not compositional.
  C{3,}N{1,10}C{3,}
  N{1,10}C{3,}            The PCBP SELEX architecture: three short C patches in
                          a single-stranded conformation (PMC549569). `features.py`
                          carries only `polyC_3` = C{3,}, i.e. one patch.

Everything here is a function of a 300-1000 nt ACGT string and nothing else.
"""

from __future__ import annotations

import re

import numpy as np

#: Prefix on every column this module emits, so an ablation can find them.
PREFIX = "tA_"

#: 5'-proximal window for the miR-122 seed, in nucleotides. The HCV sites sit at
#: 22-28 and 38-43; 60 covers both with slack and is not tuned on our labels.
MIR122_WINDOW = 60

_CCT2 = re.compile(r"(?:CCT){2,}")
_CCT3 = re.compile(r"(?:CCT){3,}")
_MIR122 = re.compile(r"(?=(ACACTCC))")          # overlapping
_PCBP = re.compile(r"C{3,}[ACGT]{1,10}C{3,}[ACGT]{1,10}C{3,}")
_CCT_UNIT = re.compile(r"(?:CCT)+")


def _n_and_dens(hits: list, n: int) -> list[float]:
    return [float(len(hits)), 1000.0 * len(hits) / n]


def motif_tier_a(seqs: list[str]) -> tuple[np.ndarray, list[str]]:
    """Tier-A motif counts. Returns (matrix, column names)."""
    names = [
        "cct2_n", "cct2_dens",
        "cct3_n", "cct3_dens",
        "cct_max_units", "cct_total_units", "cct_units_dens",
        "mir122_n", "mir122_dens",
        "mir122_5p_n", "mir122_5p_any", "mir122_frac_pos_first",
        "pcbp_selex_n", "pcbp_selex_dens", "pcbp_selex_any",
        "pcbp_selex_frac_pos_first",
    ]
    names = [PREFIX + x for x in names]
    rows = np.zeros((len(seqs), len(names)), dtype=np.float32)

    for r, raw_s in enumerate(seqs):
        s = raw_s.upper().replace("U", "T")
        n = max(len(s), 1)
        f: list[float] = []
        f += _n_and_dens(_CCT2.findall(s), n)
        f += _n_and_dens(_CCT3.findall(s), n)

        # How long the longest (CCT) ladder actually gets, and how much of the
        # sequence is in one. A count of hits cannot tell (CCT)2 from (CCT)7.
        units = [len(m) // 3 for m in _CCT_UNIT.findall(s)]
        total_units = float(sum(u for u in units if u >= 2))
        f += [float(max(units) if units else 0.0), total_units,
              1000.0 * total_units / n]

        m122 = [m.start() for m in _MIR122.finditer(s)]
        f += [float(len(m122)), 1000.0 * len(m122) / n]
        head = [p for p in m122 if p < MIR122_WINDOW]
        f += [float(len(head)), float(bool(head)),
              (m122[0] / n) if m122 else 1.0]

        pcbp = [m.start() for m in _PCBP.finditer(s)]
        f += [float(len(pcbp)), 1000.0 * len(pcbp) / n, float(bool(pcbp)),
              (pcbp[0] / n) if pcbp else 1.0]

        rows[r] = f
    return rows, names


if __name__ == "__main__":
    import pandas as pd

    df = pd.read_csv("Data/WinOmicsHack_YP_IRES_train.tsv", sep="\t")
    X, nm = motif_tier_a(df.sequence.tolist())
    print(f"{X.shape[1]} columns on {X.shape[0]} rows")
    for i, name in enumerate(nm):
        col = X[:, i]
        print(f"  {name:32s} mean {col.mean():9.4f}  nonzero "
              f"{float((col != 0).mean()):6.3f}")
