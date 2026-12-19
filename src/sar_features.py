"""Biological Structure-Activity Relationship (SAR) features for IRES screening.

Strictly sequence-only (no taxonomy, family, organism, or cluster).
Designed to capture mechanisms highlighted by IRES biology & mentor guidance:
  1. ITAF binding motifs (PTBP1, PCBP2, hnRNP A1, La/SSB, HuR, UNR, G/C-runs)
     computed globally and across 3 positional regions (5', core, 3').
  2. Polypyrimidine tract (PPT) geometry, upstream AUG / uORF structure,
     Kozak context at 3'-most AUG, and Yn-Xm-AUG spacing (classic viral IRES).
  3. Local complementarity to conserved human 18S rRNA 3'-region (ribosome
     recruitment via base-pairing, including G:U wobble pairs).
  4. Regional nucleotide composition, GC/AT skew, dinucleotide/trinucleotide
     Shannon entropy, and 5'-to-3' compositional gradients.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pandas as pd


# ITAF / IRES-relevant sequence motifs (DNA alphabet ACGT, where T = U)
ITAF_MOTIFS: dict[str, tuple[str, ...]] = {
    "ptbp1": ("TCTT", "CTCT", "TTCT", "TCTC", "CTTT"),      # PTBP1 (polypyrimidine)
    "pcbp2": ("CCCT", "CCCC", "TCCC", "CCTC"),              # PCBP2 / hnRNP E2
    "hnrnpa1": ("TAGG", "TTAG", "TAGGG"),                   # hnRNP A1
    "la_ssb": ("TTTT", "TTTTT"),                            # La / SSB (poly-U)
    "hur": ("ATTTA", "TTTA", "TATTT"),                      # HuR / ELAVL1 (ARE)
    "unr": ("AAGAA", "AAGAT", "AAGAC", "AAGAG"),            # UNR / CSDE1 (purine-rich)
    "gnra": ("GAAA", "GAGA", "GCAA", "GGAA", "GTAA",
             "GACA", "GGGA", "GTGA"),                       # GNRA tetraloops (domain III/IV)
    "eif4g_a": ("AAAA", "AAAAA", "AAAGA"),                  # A-rich / eIF4G / PABP
    "g_run": ("GGG", "GGGG"),                               # G-rich / G4 propensity
    "c_run": ("CCC", "CCCC"),                               # C-rich loops
    "cpg": ("CG",),                                         # CpG dinucleotide
    "upa": ("TA",),                                         # UpA dinucleotide (RNase L)
}

# Conserved human 18S rRNA 3'-tail motifs (RNA -> DNA alphabet, reverse-complemented
# for direct sense-strand matching; plus wobble-aware scoring below)
# Human 18S rRNA 3'-end: 5'-...GGAUCAUUA-3' and internal helix-26/Gtx CCUCCU region
RRNA_18S_TARGETS = (
    "TTCCUCCU".replace("U", "T"),   # Gtx-like 18S rRNA complementarity segment
    "GATCACCT".replace("U", "T"),   # 18S 3'-end anti-SD region
    "TCACCTCC".replace("U", "T"),   # 18S 3'-tail core
)

WC_PAIRS = {("A", "T"), ("T", "A"), ("C", "G"), ("G", "C")}
WOBBLE_PAIRS = {("G", "T"), ("T", "G")}


def _count_motifs(seq: str, motifs: tuple[str, ...]) -> int:
    total = 0
    for m in motifs:
        start = 0
        while True:
            idx = seq.find(m, start)
            if idx == -1:
                break
            total += 1
            start = idx + 1
    return total


def _max_run(seq: str, chars: str) -> tuple[int, float]:
    best = 0
    cur = 0
    in_long = 0
    for ch in seq:
        if ch in chars:
            cur += 1
            if cur > best:
                best = cur
        else:
            if cur >= 6:
                in_long += cur
            cur = 0
    if cur >= 6:
        in_long += cur
    return best, in_long / max(len(seq), 1)


def _shannon_entropy(seq: str, k: int) -> float:
    n = len(seq) - k + 1
    if n <= 0:
        return 0.0
    counts = Counter(seq[i:i + k] for i in range(n))
    ent = 0.0
    for c in counts.values():
        p = c / n
        ent -= p * math.log2(p)
    return ent


def _best_18s_hybrid(seq: str, target_5to3: str) -> tuple[float, float]:
    """Max & top-3 mean local base-pairing score (WC=1.0, GU=0.5) against 18S target."""
    # Reverse target so sliding window aligns 5'->3' seq against 3'->5' rRNA
    t_rev = target_5to3[::-1]
    w = len(t_rev)
    if len(seq) < w:
        return 0.0, 0.0
    scores = []
    for i in range(len(seq) - w + 1):
        sub = seq[i:i + w]
        s = 0.0
        for a, b in zip(sub, t_rev):
            if (a, b) in WC_PAIRS:
                s += 1.0
            elif (a, b) in WOBBLE_PAIRS:
                s += 0.5
        scores.append(s / w)
    scores.sort(reverse=True)
    return scores[0], float(np.mean(scores[:3]))


def _extract_one(seq: str) -> dict[str, float]:
    s = seq.upper().replace("U", "T")
    L = max(len(s), 1)
    f: dict[str, float] = {}

    # 3 positional regions: 5' (first 30% / up to 120 nt), core, 3' (last 120 nt)
    w_end = min(120, L // 3)
    s5 = s[:w_end]
    s3 = s[-w_end:]
    smid = s[w_end:L - w_end] if L > 2 * w_end else s

    # 1. ITAF motif densities: global + 5' / mid / 3' + 3'-vs-5' contrast
    for name, motifs in ITAF_MOTIFS.items():
        g = _count_motifs(s, motifs) / L * 100.0
        d5 = _count_motifs(s5, motifs) / max(len(s5), 1) * 100.0
        dm = _count_motifs(smid, motifs) / max(len(smid), 1) * 100.0
        d3 = _count_motifs(s3, motifs) / max(len(s3), 1) * 100.0
        f[f"sar_itaf_{name}_glob"] = g
        f[f"sar_itaf_{name}_5p"] = d5
        f[f"sar_itaf_{name}_mid"] = dm
        f[f"sar_itaf_{name}_3p"] = d3
        f[f"sar_itaf_{name}_3p_minus_5p"] = d3 - d5

    # 2. Polypyrimidine tract (PPT) & purine/G/C runs
    ppt_max, ppt_frac6 = _max_run(s, "CT")
    ppt_3p_max, ppt_3p_frac6 = _max_run(s[-150:], "CT")
    pur_max, pur_frac6 = _max_run(s, "AG")
    g_max, _ = _max_run(s, "G")
    c_max, _ = _max_run(s, "C")
    t_max, _ = _max_run(s, "T")
    f["sar_ppt_max_len"] = float(ppt_max)
    f["sar_ppt_frac6"] = ppt_frac6
    f["sar_ppt_3p150_max_len"] = float(ppt_3p_max)
    f["sar_ppt_3p150_frac6"] = ppt_3p_frac6
    f["sar_pur_max_len"] = float(pur_max)
    f["sar_pur_frac6"] = pur_frac6
    f["sar_g_max_run"] = float(g_max)
    f["sar_c_max_run"] = float(c_max)
    f["sar_t_max_run"] = float(t_max)

    # 3. uORF / upstream AUG & Yn-Xm-AUG spacing geometry
    aug_pos = [m.start() for m in re.finditer("ATG", s)]
    f["sar_uaug_count"] = float(len(aug_pos))
    f["sar_uaug_density"] = len(aug_pos) / L * 100.0
    f["sar_uaug_5p_count"] = float(sum(p < L // 2 for p in aug_pos))
    f["sar_uaug_3p_count"] = float(sum(p >= L // 2 for p in aug_pos))
    f["sar_uaug_last100"] = float(sum(p >= L - 100 for p in aug_pos))
    f["sar_uaug_last50"] = float(sum(p >= L - 50 for p in aug_pos))

    # Distance from last AUG to 3' end & Kozak-like score at 3'-most AUG
    if aug_pos:
        last_aug = aug_pos[-1]
        f["sar_last_aug_dist_3p"] = float(L - last_aug) / L
        kozak = 0.0
        if last_aug >= 3 and s[last_aug - 3] in ("A", "G"):
            kozak += 1.0
        if last_aug + 3 < L and s[last_aug + 3] == "G":
            kozak += 1.0
        f["sar_last_aug_kozak"] = kozak
    else:
        f["sar_last_aug_dist_3p"] = 1.0
        f["sar_last_aug_kozak"] = 0.0

    # Yn-Xm-AUG: find all PPTs (>=6 C/T) in 3'-half and check if an AUG sits 10-35 nt downstream
    ppts = [(m.start(), m.end()) for m in re.finditer("[CT]{6,}", s)]
    best_yn_xm_aug = 0.0
    min_ppt_to_aug = 999.0
    for ps, pe in ppts:
        if ps < L * 0.4:
            continue
        for ap in aug_pos:
            dist = ap - pe
            if 0 <= dist < min_ppt_to_aug:
                min_ppt_to_aug = float(dist)
            if 8 <= dist <= 40:
                best_yn_xm_aug = max(best_yn_xm_aug, float(pe - ps))
    f["sar_yn_xm_aug_ppt_len"] = best_yn_xm_aug
    f["sar_min_ppt_to_aug_dist"] = min(min_ppt_to_aug, 200.0) / 200.0

    # Stop codon density & longest ORF fraction across 3 reading frames
    stops = sum(s.count(st) for st in ("TAA", "TAG", "TGA"))
    f["sar_stop_density"] = stops / L * 100.0
    max_orf = 0
    for frame in range(3):
        cur_start = -1
        for pos in range(frame, L - 2, 3):
            cod = s[pos:pos + 3]
            if cod == "ATG" and cur_start == -1:
                cur_start = pos
            elif cod in ("TAA", "TAG", "TGA") and cur_start != -1:
                max_orf = max(max_orf, pos - cur_start)
                cur_start = -1
        if cur_start != -1:
            max_orf = max(max_orf, L - cur_start)
    f["sar_max_orf_frac"] = max_orf / L

    # 4. 18S rRNA local complementarity (global and 3'-200nt)
    s3_200 = s[-200:]
    for idx, tgt in enumerate(RRNA_18S_TARGETS):
        mx_g, top3_g = _best_18s_hybrid(s, tgt)
        mx_3, top3_3 = _best_18s_hybrid(s3_200, tgt)
        f[f"sar_18s_{idx}_max_glob"] = mx_g
        f[f"sar_18s_{idx}_top3_glob"] = top3_g
        f[f"sar_18s_{idx}_max_3p"] = mx_3
        f[f"sar_18s_{idx}_top3_3p"] = top3_3

    # 5. Regional GC/CT/skew & sequence complexity
    for tag, sub in (("5p", s5), ("mid", smid), ("3p", s3)):
        n = max(len(sub), 1)
        a, c, g, t = sub.count("A"), sub.count("C"), sub.count("G"), sub.count("T")
        f[f"sar_gc_{tag}"] = (g + c) / n
        f[f"sar_ct_{tag}"] = (c + t) / n
        f[f"sar_gc_skew_{tag}"] = (g - c) / max(g + c, 1)
        f[f"sar_at_skew_{tag}"] = (a - t) / max(a + t, 1)
    f["sar_gc_3p_minus_5p"] = f["sar_gc_3p"] - f["sar_gc_5p"]
    f["sar_ct_3p_minus_5p"] = f["sar_ct_3p"] - f["sar_ct_5p"]
    f["sar_ent_k2"] = _shannon_entropy(s, 2)
    f["sar_ent_k3"] = _shannon_entropy(s, 3)
    f["sar_ent_3p_k2"] = _shannon_entropy(s3, 2)
    f["sar_log_len"] = math.log(L)

    return f


def build_sar_features(sequences: list[str]) -> pd.DataFrame:
    """Return a DataFrame of biological SAR features (sequence-only, deterministic)."""
    rows = [_extract_one(seq) for seq in sequences]
    return pd.DataFrame(rows, dtype=np.float32)
