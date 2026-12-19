# Scorer replica, scoring structure and the branch experiments

Heorhii, 19.12. Supersedes the standalone `docs/ARCHITECTURE.md`, which is gone —
its biology went to [`../biology/01-heorhii-ires-type-tropism.md`](../biology/01-heorhii-ires-type-tropism.md)
and its failure modes to [`../presentation/limitations.md`](../presentation/limitations.md).

Provenance labels, per the `harness/` convention:
`[measured]` ran here and the number is reproducible · `[leaflet]` from
`Submission/scoring_leaflet.pdf` · `[derived]` follows algebraically from the
formulas · `[assumption]` our reading, flippable.

Reading aids published as pages, same content as this file up to 19.12 18:00:
`claude.ai/artifact/GfsvtJY3vNDDue4juyevfr` (reference) and
`claude.ai/artifact/Nyjkp4aJ1rZLCxrp6SfwMv` (the short version).

---

## 1. The scorer, and why we trust it

`src/scoring.py` reconstructs the official scorer from the leaflet. The official
`eval_scripts/scoring.py` was not shipped, so this is a reconstruction, not a copy.

**The check that makes it trustworthy** `[measured]`: kappa recomputed from the
training actives comes out 0.851771 / 1.065814 / 0.642178 against the leaflet's
0.8518 / 1.0658 / 0.6422. An exact match on three independent constants means we
read the data and the formulas the same way the organizers do.

Reference points from the self-test `[measured]`, all on the training table used
as a stand-in benchmark:

| Scenario | B1 | B2 | B3 | B4 | total |
|---|---:|---:|---:|---:|---:|
| Perfect prediction | 21.00 | 18.00 | 15.00 | 21.00 | **75.000** |
| Constant kappa per cell type | 0 | 0 | 0 | 0 | **0.000** |
| Random | — | — | — | — | **0.477** |
| Truth plus sigma = 0.5 log2 noise | 19.4 | 12.9 | 1.3 | 19.4 | **53.054** |
| Cell-type blind (one value for all three) | 12.72 | 8.96 | 0.54 | **0.00** | **22.218** |

The last row is the one to remember: **a model that ignores cell type scores zero
on block 4 and caps at 22.2 of 75.** Check `std(delta) > 0` before every submission.

Five judgement calls the leaflet leaves open are listed as `ASSUMPTIONS` in the
module and are one edit each to flip. The harshest reading was taken everywhere:
an undefined Spearman scores 0, not NaN.

---

## 2. Two structural facts that shape every branch

### 2.1 Only block 3 sees absolute values — the separation theorem

`[derived, verified numerically]` For a positive affine rescale applied with
**one scale shared across all cell types**,

```
y'_c = kappa_c + s * (y_c - m_c)
```

blocks 1, 2 and 4 are **exactly** unchanged: AP is invariant under any strictly
increasing transform, within-cell Spearman likewise, and the pairwise deltas
transform affinely, which preserves their ranking.

`[measured]` Blocks 1, 2 and 4 came out identical to three decimals at
s = 0.05, 0.10, 0.20, 0.30.

**A per-cell scale breaks this.** `[measured]` Per-cell optima gained +1.28 on
block 3 but cost **-1.92** on block 4; the mtubes-tcell pair fell from +0.601 to
+0.334. Net loss. **Calibrate with one shared scale, always.**

### 2.2 Blocks 2 and 3 are one quantity, not two

`[derived]` R_hi is defined in the leaflet as the error of the constant predictor
kappa on the benchmark actives. For a predictor correlating rho with the truth on
those actives, the achievable error after correct calibration is

```
RMSE(rho) = sqrt( R_hi^2 * (1 - rho^2) + b^2 * rho^2 )
```

where b is the unknown offset between the benchmark actives' mean and kappa. With
b = 0 this is `R_hi * sqrt(1 - rho^2)`.

So **rho on the actives governs 33 of the 75 points**, blocks 2 and 3 together:

| rho on actives | B2 | B3 | B2+B3 of 33 |
|---:|---:|---:|---:|
| 0.32 — where branch A sits | 5.8 | 1.2 | 7.0 |
| 0.60 | 10.8 | 4.0 | 14.8 |
| 0.80 | 14.4 | 8.1 | 22.5 |
| 0.90 | 16.2 | 11.4 | 27.6 |

Block 3 is not a separate target to chase; it accrues as rho rises, and at high rho
it pays **more** than block 2 does. Going 0.8 -> 0.9 is +1.8 on block 2 and +3.3 on
block 3.

**The bias term is a real risk we cannot measure** `[assumption]`: at rho -> 1, b
becomes the error floor. At rho = 0.9, b = 0.2 turns 11.4 points into 8.6. Say this
on the limitations slide.

### 2.3 Why the training split cannot measure block 3 at all

`[measured]` The constant-kappa RMSE on the **training** actives is
0.6614 / 0.7677 / 0.4345, every one of them **above** the leaflet R_hi of
0.4911 / 0.6976 / 0.3858. The benchmark is tighter than training by construction.

Consequence: block 3 reads 0.000 on our proxy at every shrinkage alpha we tried.
**Project it with the formula above; never tune the scale on the training proxy.**
`src/block3.py` does this.

---

## 3. Branches and what they scored

All numbers out-of-fold, `GroupKFold(n_splits=5)` on `cluster`, seed 42, single
seed — so they are the **optimistic** column only.

`[measured]` Branch A under both protocols, five seeds: **35.42 +/- 0.11 on cluster,
19.07 +/- 0.42 on family, a gap of 16.35 points.** The family protocol retains 42% of
block 1, 49% of block 2 and 65% of block 4. Everything in the table below should be read
as roughly halving under a family split, with block 4 holding up best. Details and the
reasoning in [`02-experiment-log.md`](02-experiment-log.md).

| Branch | B1 | B2 | B3 | B4 | total |
|---|---:|---:|---:|---:|---:|
| Team baseline, ridge on k-mers (from AGENTS.md) | 8.4 | 2.2 | 0.0 | 10.3 | 20.9 |
| **A** — 2117 features + LightGBM per cell | 13.59 | 5.83 | 0.00 | 16.42 | **35.83** |
| **A + G**, shared-scale calibrated | 13.52 | 6.79 | 1.68¹ | 16.14 | **38.13** |
| Control: length as the only feature | 11.30 | 5.97 | 0.00 | 12.48 | 29.75 |

¹ projected analytically, see 2.3.

### 3.1 Branch A — features plus gradient boosting

`src/features.py`, 2117 features: global k-mers k = 1..5 (1364), head/tail 120-nt
window k-mers k = 1..4 (680), ITAF motif and composition counts (59), ViennaRNA
structure (14). Structure costs ~14 min on 8 cores for 1686 sequences and is cached
to `artifacts/struct_train_pf.npy`; later runs are seconds.

`[measured]` Per cell: AP 0.549 / 0.790 / 0.873; rho on actives 0.196 / 0.309 /
0.467; RMSE on actives 1.858 / 1.349 / 0.627. Delta Spearman +0.601 / +0.859 /
+0.885.

Top features are C-rich motifs in the 5' window — `head_k2_CC`, `m_polyC_3_n`,
`head_k3_CCC`, `head_k4_CCCA` — plus `length`, which is dealt with in section 4.
The C-rich signal lines up with PCBP1/2 as ITAFs; see the biology note.

### 3.2 Branch G — two stages, and why replacing A with it failed

Hypothesis: block 2 measures ordering **among actives**, but branch A trains on a
set that is 88% inactive, so it separates active from inactive well and orders the
actives badly. Stage 1 a binary classifier, stage 2 a regressor trained **only on
actives**.

`[measured]` The hypothesis held: rho on actives rose 0.324 -> 0.439 mean, and to
0.519 for tcell. Block 2 rose 5.83 -> 7.90.

**But block 4 collapsed, 16.42 -> 0.28.** Block 4's strength in branch A came from
the **full-range** prediction: the hepa-vs-rest axis is largely about whether an
element is active at all (56% vs 12%), and an actives-only regressor discards that
by construction. I did not foresee this.

### 3.3 The blend, and the trade-off it exposes

Resolution follows from 2.1: an additive term that is **shared** across cell types
leaves block 4 untouched. Split branch G's contribution into a shared part (free
for block 4) and a per-cell residual (paid for).

`[measured]` Best at nu_shared = 1.0, nu_cell = 0.4 -> **38.13**. Cluster bootstrap,
400 resamples, blocks 1+2+4: mean gain **+0.62**, 95% CI **[+0.20, +1.05]**,
positive in **100%** of resamples.

The trade-off is explicit and has an interior maximum almost immediately:

| nu_cell | B2 | B4 | B2+B4 |
|---:|---:|---:|---:|
| 0.0 | 6.28 | 16.42 | 22.70 |
| 0.2 | 6.41 | 16.34 | **22.75** |
| 0.4 | 6.46 | 16.14 | 22.60 |
| 0.6 | 6.51 | 15.89 | 22.40 |

**Structural conclusion.** The 12-point headroom in block 2 is **not freely
available** — part of it is locked against block 4 by the one-number-per-cell
constraint. Reweighting a fixed feature set is exhausted at about +1 point. Further
gains need a better **representation**, which is the argument for the neural and
pretrained branches.

**Caveat** `[measured]`: nu and s were tuned on the same OOF they are scored on, so
+1.02 is optimistically biased. The bootstrap tests stability, not generalisation.

---

## 4. The length dependence

The biological reading is in [`../biology/01-heorhii-ires-type-tropism.md`](../biology/01-heorhii-ires-type-tropism.md). The ML facts:

`[measured]`

- **Length alone scores 29.75 of 75** — 83% of branch A's block 1, 76% of its
  block 4, and block 2 **higher** than branch A's (5.97 vs 5.83).
- **Removing `length` and `log_length` costs only -2.17** (35.83 -> 33.66).
- Inside narrow length sextiles, where length is nearly constant, the no-length
  model still orders the targets at Spearman 0.53-0.82 for mtubes, against
  0.11-0.42 for a length-only control.

**Reading.** Length and sequence content are largely **redundant**: both index the
same latent variable, the IRES type. Content does it finely and transferably;
length does it coarsely and fragilely. Keep length — it is honest, available at
inference, and worth 2 points — but hold `artifacts/oof_nolength.npy` as the
fallback if the benchmark's length distribution differs.

**The control is not zero, which understates the case.** A sextile spans 40-230 nt,
enough for a length-only model to keep ordering inside it. The true margin of
content over length is therefore larger than the table shows.

---

## 5. What is not done

Neural branches, pretrained RNA encoders frozen or LoRA-tuned, pretraining on
GSE74277, stacking across branches, the inference script required by deliverable 2,
and the submission itself. Model inventory with verified HuggingFace ids, licences
and length limits is in [`01-architecture-research.md`](01-architecture-research.md).

---

## 6. Model ids: the three corrections not in the main inventory

[`01-architecture-research.md`](01-architecture-research.md) is the inventory; this is only
what a second research pass found that it does not list. `[literature, via agent, checked
against the HuggingFace API on 19.12 — not verified by me]`

**Ids that do not exist.** A branch starting from any of these loses an hour to a 404:
`lbcb-sci/RiNALMo`, `arcinstitute/evo-1-8k-base`, `arcinstitute/evo-1-131k-base`,
`multimolecule/splicebert-510nt`. Evo 1 lives under `togethercomputer/`, not
`arcinstitute/`. `InstaDeepAI/NTv3_*` exists but is gated.

**A model that silently truncates our input.** `multimolecule/rnaernie` has 513 positions.
Our sequences run to 1000 nt, so it would not see half of the longer ones — and length
bands matter here (section 4). `multimolecule/utrbert-3mer` has the same problem at 512.
`multimolecule/mrnafm` is codon-tokenized, which is wrong for UTR-like input.

**What clears the 1000-nt bar:** `multimolecule/rinalmo-giga` (650.9M, 1024 positions,
AGPL-3.0), `rinalmo-mega` (148M), `multimolecule/rnafm` (99.5M, 1026, AGPL-3.0),
`multimolecule/splicebert` (19.7M, 1026),
`InstaDeepAI/nucleotide-transformer-v2-500m-multi-species` (498M, 6-mer, 2050 tokens,
CC-BY-NC-SA, needs `trust_remote_code=True`).

**Licences, since the partner is a pharma company.** The `multimolecule` ports are
**AGPL-3.0** and NT-v2 is **CC-BY-NC-SA**. Non-commercial and copyleft terms may be a
blocker for anything Yuria-Pharm would actually use. Worth one sentence to the mentor
before a branch is built on them, not after.
