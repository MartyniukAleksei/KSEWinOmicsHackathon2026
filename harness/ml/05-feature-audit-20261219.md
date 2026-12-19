# Sequence feature audit and hypotheses — 19 December 2026

This report uses the latest *locally available* repository snapshot, commit `9ed6ade`, and the
organizer-provided 1,686-row training TSV. It reviews existing features before
adding any new model input. All measurements here are descriptive, computed on
the training table or the existing 14-column ViennaRNA cache. No new
cross-validation score, model improvement, or benchmark score is claimed.
The remote GitHub host was unreachable from the terminal on 19 December;
therefore newer, un-fetched remote commits cannot be ruled out.

The only inference inputs are `guid` and `sequence`. Annotation and response
columns are useful for audits and fold assignment, never for prediction.
Descriptions here intentionally remain at the level of broad feature families.
They do not nominate individual sequence motifs or sequence changes.

## Repository state and provenance

- The main checkout was on `s4/representation` at `9ed6ade`. The previous
  `origin/main` observed locally was `2e47cee`. S4 had added
  `harness/ml/04-s4-frozen-rnafm-embeddings.md` with three-seed results and
  the frozen embedding scripts.
- Branch A uses 2,117 sequence-derived features from `src/features.py`.
  There are 1,364 global k-mer fractions, 680 end-window k-mer fractions,
  59 motif/composition/length fields and 14 cached structure fields.
- `src/length_check.py` and the branch A evaluation scripts select
  `best_iteration` using the same outer validation labels that are later
  scored. These results are useful exploratory diagnostics, but they are not
  fully held-out estimates of the whole fitting procedure.
- A separate diagnostic run in an isolated checkout selected LightGBM rounds
  on an inner training fold and refitted on the outer training portion. The
  saved 5-fold `artifacts/folds.npz` assignments were used for both protocols;
  for each outer fold, the *next* saved fold served as the inner validation
  partition of the outer training data. Three cell heads were fit with
  LightGBM's original S4 settings, 1,500 maximum rounds, patience 100,
  seed 42. Score is the 75-point local scorer, on the final outer OOF:

  | Protocol | A | A + frozen RNA-FM midlate | Difference |
  |---|---:|---:|---:|
  | cluster | 35.420 | 35.095 | -0.325 |
  | family | 14.708 | 14.882 | +0.175 |

  Its modified code and log are in the separate local `m1-worktree` checkout,
  under `work/gpu/eval_embed.py` and `artifacts/m1_honest.log`; they have **not**
  been merged into this branch. These are
  **one-seed diagnostics**, not a replacement for multi-seed results. The S4
  report gives +1.70 ± 0.10 across three seeds for A+both under `family`,
  using the original outer-fold early-stopping procedure. The two findings
  have different feature sets and validation procedures, so the apparent
  discrepancy must be resolved before making an integration claim.

## Directly measured feature checks

| Check | Result | Implication |
|---|---:|---|
| Number of sequence rows | 1,686 | Modest sample size relative to 2,117 input fields |
| Unique sequences | 1,686 | No exact sequence duplicates |
| Length | 300–1,000 nt | Unnormalised counts and energies change with size |
| Median length | 619 nt | All examples are long relative to small sequence motifs |
| GC fraction, minimum / Q1 / median / Q3 / maximum | 0.229 / 0.420 / 0.485 / 0.509 / 0.673 | Composition varies materially |
| Spearman(length, GC) | +0.113 | Weak pooled association does not rule out confounding by family |
| Spearman(length, MFE) | -0.867 | Raw free energy largely tracks size |
| Spearman(GC, MFE per nt) | -0.835 | Length normalisation does not remove composition effects |
| Spearman(length, ensemble energy) | -0.882 | Another size-sensitive field |
| Spearman(length, MFE minus ensemble energy) | +0.895 | Raw energy difference is strongly size-sensitive |
| Spearman(length, hairpin count) | +0.829 | Raw count should be interpreted against sequence length |
| `paired_frac - 2 * open_frac` | exactly 0 for all 1,686 rows | `open_frac` is an exact duplicate in different units |
| Missing `family` labels | 594 rows | Annotated-family analysis excludes or separately handles these rows |
| `organism == unidentified` | 1,062 rows | Different column and concept from missing `family` |
| Picornaviridae / Flaviviridae size | 706 / 104 rows | Annotated families are highly imbalanced |
| Picornaviridae / Flaviviridae median length | 721 / 385 nt | Length may encode family identity |

The structural numbers were read from `artifacts/struct_train_pf.npy` in the
main checkout, paired with the current train TSV by row order. The cache has
shape `(1686, 14)`. Since the loader checks only array shape, these values
should be reconfirmed against a sequence fingerprint if the underlying TSV or
folded sequence order ever changes.

For reproducibility, use the committed `work/eda/feature_audit.py` from the
repository root: `.venv/bin/python work/eda/feature_audit.py`. It reads the
read-only training TSV and the existing structure cache; it does not train or
write a model. Correlations in the table are Spearman across all 1,686 rows,
rounded to three decimals. Quartiles are the standard linear-interpolation
quantiles from pandas/numpy. The historical length control and S4 scores above
are quoted from their respective reports, not recomputed by this script.

### A concrete naming error

`src/features.py` computes
`paired_frac = count(non-dot characters in MFE dot-bracket) / n`
and `open_frac = count('(') / n`. Every base pair contributes one opening and
one closing bracket, so the latter is **half the fraction of paired
nucleotides**. It does not measure the open or unpaired fraction. This was
checked on all cached rows with a maximum absolute residual of zero. The
separately computed `punp_mean` is an ensemble estimate of the mean
probability of a nucleotide being unpaired; it is a different quantity.
Suggested correction is to rename the misleading field or remove the
duplicate, keeping existing column order stable until retraining is planned.

## Feature hypotheses and how to assess each

### 1. Length and broad composition

**Existing representation.** `length`, `log_length`, base fractions, GC
fraction, pyrimidine fraction, global k-mer fractions.

**Evidence.** The existing length-only control scored 29.75/75 under the
original `cluster` CV, seed 42, according to
`03-heorhii-scoring-and-experiments.md`. The biology note reports a family
contrast and a length-associated signal. The 706/104 annotated-family counts
and 721/385 nt medians above confirm that family and length can be entangled.
This control did not establish portability across held-out families.

**Hypothesis.** Size and composition can be useful coarse descriptors while
also acting as shortcuts for family identity or source of the sequence. A
composition summary might distinguish cases with the same length, though it
cannot establish a molecular mechanism.

**Discriminating test.** Compare baseline, length alone, composition alone and
their combination on the **same saved cluster and family folds**, with
training-only early stopping. Report per-block scores and active-only
correlations for all three cells, paired across seeds. Repeat comparisons
within broad length strata as a diagnostic, with a suitable sample-size check.
Assess performance of each family held out, especially the largest one.

**Risk.** `comp_A + comp_C + comp_G + comp_T = 1` exactly. `GC` and
`pyrimidine` are deterministic sums of those fractions. Some redundancy is
harmless for trees, but importance rankings among these fields are not
independent evidence. `log_length` is a deterministic transform of length.

### 2. Positional summaries

**Existing representation.** Global k-mers and separate 120-nt windows at the
two ends. The windows do not overlap because the shortest sequence is 300 nt.

**Evidence.** The existing model gives end-window features high importance
under its original `cluster` CV. Importance alone cannot distinguish a
portable biological signal from an assay-construction boundary or family
signature. The train TSV does not describe precisely how the segment was
selected relative to the tested construct.

**Hypothesis.** Positional summaries can retain ordering information lost in
global composition, but the fixed 120-nt window may encode source-specific
boundaries. This is a **representation** hypothesis, not a claim about a
particular functional motif.

**Discriminating test.** Predeclare a small number of coarse windowing
strategies, compare against the global-only baseline using both saved
protocols, and inspect sensitivity to small boundary shifts. If the signal
disappears on `family` CV or under modest shifts, treat it as fragile.
Preserve sequence direction in controls.

**Risk.** Trying many offsets on the same OOF labels would overfit model
selection. Record the chosen windowing rule before viewing held-out scores.

### 3. Predicted secondary-structure summaries

**Existing representation.** Fourteen fields from ViennaRNA MFE and partition
function calculations, including energies, pairing and ensemble quantities.

**Evidence.** Four raw counts or energies strongly track length, as quantified
above. Energy per nucleotide still tracks GC. `open_frac` is duplicate and
misnamed. `src/features.py` calls `RNA.fold_compound(s)` on the supplied
sequence; its output is an in-silico structure prediction, not a measurement of
the structure inside the assay.

**Hypothesis.** Correctly normalised ensemble properties might capture
information absent from k-mer counts. The incremental information must be
tested after controlling for length and GC, because raw energy can simply
restate them.

**Discriminating test.** Using the same precomputed structure cache, compare
length/composition baseline to the same model plus compact structural
summaries on both saved CV protocols. Inspect the difference between MFE-only
and ensemble-derived summaries, rather than treating 14 fields as 14
independent biological observations. Fit any scaling or dimensionality
reduction on training folds only.

**Limits.** The assay's circular versus linear reporter context has not been
verified in the provided documents. The current default folding invocation
does not document a circular option. Structural predictions can be affected
by model assumptions and alternative structures; a single MFE structure is
not experimental confirmation. ViennaRNA documentation explains the
partition-function ensemble and base-pair probabilities:
https://www.tbi.univie.ac.at/RNA/ViennaRNA/refman/usage/tutorial/RNAfold.html
and its Python API documents ensemble defect:
https://www.tbi.univie.ac.at/RNA/ViennaRNA/doc/html/api_python.html .

### 4. Broad sequence complexity

**Existing representation.** The current feature file includes longest runs
of several character classes and overlapping k-mer counts. No explicit
whole-sequence entropy summary is present.

**Hypothesis.** A small number of complexity summaries could distinguish
compositionally similar sequences with different repetition patterns. The
same descriptors could also reflect synthesis, sequence selection or assay
artifacts.

**Discriminating test.** Assess whether a coarse entropy or repetitive-content
summary adds information beyond length, composition and existing run
statistics using paired CV. Evaluate stability across families and against
simple compositional controls; do not interpret a one-fold association as a
mechanism.

**Risk.** Short runs and k-mer fractions already carry much of this signal.
The burden is on the new descriptors to show a robust *incremental* effect.

### 5. Redundancy and dimensionality of existing k-mer blocks

**Existing representation.** 2,044 of 2,117 fields are global and end-window
k-mer fractions. Many share deterministic sum constraints at each k and
correlated count structure. With 1,686 sequences, this is a high-dimensional
supervised setting.

**Hypothesis.** A smaller, predeclared representation could generalise as well
or better across families and reduce sensitivity to spurious correlations.
Simple shrinkage or grouping are general statistical possibilities, with no
guarantee of benefit.

**Discriminating test.** Compare broad feature-group removals one at a time,
including structural, global and end-window blocks, using the same CV folds
and seed set. Any projection of input features must be fit *inside* the
training split. The existing S4 `A+pca64` experiment fitted PCA on all 1,686
rows and labels it transductive, so it is a sensitivity check, not a clean
held-out comparison.

**Risk.** The original feature groups and their reported importance were
selected after looking at the same small dataset. Repeated ablation searches
create selection bias. A small positive difference after many tries needs
independent verification.

### 6. Optional RNA-seq context

**Existing representation.** The optional extension has 13 RNA-seq profiles
from three cell types across three different GEO series. It is a source of
cell-type context and has no per-IRES activity labels.

**Hypothesis.** These measurements may help interpret cell differences but
offer only three distinct cell-type contexts for fitting a relation between a
profile and an IRES response. Treating 13 samples as 13 independently labelled
IRES conditions would inflate the sample count.

**Discriminating test.** Compare qualitative interpretation with and without
the optional profiles. If numerical descriptors are ever tried, predefine
normalisation and show a paired CV comparison against cell-type identity
alone. The extension README explicitly says raw count values across studies
are not calibrated expression differences. RNA levels do not establish
protein abundance.

## Cross-cutting quality gates

1. Use `artifacts/folds.npz` and verify GUID order. Report both
   `cluster` and `family` scores, the seed count and paired differences.
2. Select boosting rounds and any preprocessing using only each outer
   training split. Otherwise outer-fold metrics contain selection leakage.
3. Keep `family`, `taxonomy`, `organism`, `cluster`, `log2_*` and
   `active_*` out of inference features.
4. Report each block and active-only correlations. The score total can hide
   losses in one block when another improves.
5. Check that any new cache matches a hash of the ordered input sequences,
   feature parameters and software version; matching row counts are not
   sufficient.
6. Treat the family-disjoint result as a stress test with a severe training
   support problem when the largest annotated family is held out. It is
   informative about uncertainty, not a known estimate of the organizer's
   hidden split.

## Mathematical interpretation caveat

Some earlier notes say the achievable block-3 RMSE is exactly a function of
`rho` from block 2. The regression decomposition used for this statement
requires **Pearson correlation of the numerical predictions and outcomes**
after centring. Block 2 uses **Spearman rank correlation**. A monotonic
nonlinear transform can preserve Spearman while changing Pearson and RMSE.
This is a mathematical correction relevant to interpreting feature ablations,
not a newly measured benchmark result.

## Priority and stopping rule

The first valuable change is a **measurement correction**: fix the misleading
duplicate `open_frac`, fingerprint the structure cache and remove
outer-fold early stopping from any score used to select features. Then assess
the broad, inexpensive feature groups using both protocols. The existing
evidence does not justify a claimed improvement from any new feature
proposed in this report. Keep every proposal as a hypothesis until it
survives paired, grouped validation and the final inference path.
