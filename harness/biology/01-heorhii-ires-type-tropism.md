# The hepatocyte anticorrelation is IRES type, not an artifact

Heorhii, 19.12. Partial answer to the question `common/01-case-brief.md` marks
**open**: the mentor session of 19.12 did not address the hepatocyte
anticorrelation on its merits. This note is empirical evidence that it is at least
partly real biology.

`[measured]` ran here · `[literature]` published, via research agent, not
independently verified · `[assumption]` our reading.

---

## 1. The finding

`[measured]` Activity rate by viral family, on the training table:

| Organism | n | median length | mtubes | tcell | hepa |
|---|---:|---:|---:|---:|---:|
| Enterovirus C | 114 | 745 | 0.42 | **0.69** | 0.27 |
| Enterovirus B | 97 | 741 | 0.40 | 0.62 | 0.27 |
| Enterovirus A | 81 | 744 | 0.46 | **0.70** | 0.22 |
| Rhinovirus A | 29 | 615 | 0.24 | 0.34 | 0.28 |
| **Pestivirus A** | 26 | 380 | **0.00** | **0.00** | 0.46 |
| **Pegivirus C** | 17 | 432 | **0.00** | **0.00** | **0.71** |
| unidentified | 1062 | 566 | 0.04 | 0.05 | **0.63** |

And by annotation status:

| Cell type | unidentified | annotated |
|---|---:|---:|
| mtubes | 0.043 | **0.258** |
| tcell | 0.053 | **0.391** |
| hepa | **0.626** | 0.369 |

**The sign flips for hepatocytes.** Annotated viral sequences are 6-7x more likely
to be active in myotubes and T-cells than unidentified ones, and *less* likely to be
active in hepatocytes.

## 2. Why this is tropism

`[literature]` The families split by IRES class:

- **Picornaviridae / Enterovirus** carry **type I** picornaviral IRES, ~740 nt of
  structured 5'UTR. Enterovirus C is the genus of poliovirus — the family of the PV
  IRES that every `rel_*` column is normalised against.
- **Flaviviridae / Pestivirus and Pegivirus** carry **HCV-like type III** IRES,
  ~380-430 nt, which binds 40S and eIF3 directly with almost no ITAF requirement.

`[literature]` HCV-like IRES are liver-tropic: La, PTB and the liver-specific
miR-122 all act on them, and HCV replicates in hepatocytes. Type I picornaviral
IRES are most active in muscle and neuronal tissue.

`[measured]` The data reproduces exactly that split, with the cleanest possible
contrast: the two Flaviviridae genera are active in **zero** of 43 sequences in
myotubes and T-cells, and in roughly half to three quarters of them in hepatocytes.

**So the dominant structure in the data — mtubes/tcell +0.74, each against hepa
around -0.37 — is substantially a contrast between two IRES classes with opposite
tissue preference.**

## 3. It is not mediated by length

The family signal correlates with length (type I ~740 nt, type III ~400 nt), so
length is a proxy for family, and a fair question is whether the anticorrelation is
just the length effect.

`[measured]` Partial Spearman, controlling for length:

| Pair | raw | partial on length | change |
|---|---:|---:|---:|
| mtubes-tcell | +0.744 | +0.752 | +0.008 |
| mtubes-hepa | -0.357 | -0.340 | +0.017 |
| tcell-hepa | -0.378 | -0.380 | -0.001 |

The anticorrelation survives intact. Length indexes the same latent variable; it
does not create it.

## 4. The part that *is* an artifact, and belongs on the slide

`[assumption, follows from the mentor's answer]` Each cell type's `rel_*` is
normalised against a reference IRES measured **in that same cell type**, so the
three columns have three different denominators. If PV IRES is itself strong in
myotubes and weak in hepatocytes, some of the apparent anticorrelation is division
by different numbers.

Both readings are true at once, and they are separable in principle but not with
the data we have. Honest phrasing for the deck: *the anticorrelation is dominated by
a real contrast between picornaviral and HCV-like IRES classes, with an unknown
additive contribution from per-cell-type normalisation.*

## 5. Motifs, and the limit of what literature gives us

`[measured]` Top features for myotubes and T-cells are C-rich motifs in the 5'
window: `head_k2_CC`, `m_polyC_3_n`, `head_k3_CCC`, `head_k4_CCCA`.

`[literature]` That fits PCBP1/2, which bind poly-C and are required by type I
picornaviral IRES. IRESpy reports U-rich raising and GA lowering predicted
activity; DeepIRES Grad-CAM highlights poly-U and CU-rich tracts.

**The honest limit** `[literature]`: the research pass found **no published MPRA for
myotubes, T-cells and hepatocytes specifically**. Cell-type attributions of ITAFs are
extrapolation from other systems. There is no literature calibration for block 4;
it has to be learned from these data.

Also note PCBP1/2 are broadly expressed. They plausibly explain the **shared**
strength mu, not the **specificity** delta. The per-cell axis has to come from
somewhere else.

## 6. What follows for the model

**Hepatocytes are the weak point, not length.** `[measured]` Inside narrow length
strata the model's Spearman is 0.12-0.69 for hepa against a steady 0.53-0.82 for
mtubes and tcell, and in the 383-491 nt stratum a length-only control (0.341) beats
the full model (0.146).

The reason is in the table in section 1: the liver axis rests on 43 Flaviviridae
sequences against 292 enteroviruses. There are not enough examples to learn it from
content, so the model leans on length instead.

**Concrete proposal.** Add features targeting HCV-like type III IRES, since they
carry both block 2 and block 4 for hepatocytes:

- domain IV and the IIId apical loop
- the pyrimidine tract immediately 5' of the start codon
- the pseudoknot, reachable through base-pair probabilities we already compute
- the absence of the type I structural signature, as a contrast feature

Optional descriptor, worth saying out loud and not promising: the extension RNA-seq
gives expression profiles per cell type, which is the only mechanism that could
predict for an unseen cell type. Training a profile-to-behaviour map on **three
points** degenerates into a lookup over three names. Build it cheap and optional,
and do not build a zero-shot claim on it.
