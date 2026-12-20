# Experiment log

## 2026-12-20 — final three-branch verification, five seeds

Fixed equal-weight A+G LightGBM + rank + delta on shared folds, seeds 42–46:
`cluster` **36.56 ± 0.05**, `family` **27.26 ± 0.23** (B3 = 0 on the
training proxy). A+G alone: **36.53 ± 0.05 / 17.30 ± 0.30**; paired gain
**+0.03 ± 0.08 / +9.96 ± 0.20**. No weights were tuned. A+G OOF was refitted
with fixed rounds to avoid outer-fold early stopping; this is a composition
check, not an exact reconstruction of the shipped all-data boosters. The
three-branch inference self-test passed and repeated byte-identically.
Details, M4/M2 exclusion and scripts: [`09-codex-final-ensemble-validation.md`](09-codex-final-ensemble-validation.md).

---

Newest first. Format and the two-numbers rule: see [`README.md`](README.md).

**Status note, 19.12.** Branch A has both protocols at five seeds — the entry dated 19:41.
The shipped blend now has both protocols too, at one seed, plus a nested check on its
constants — the top entry. The length ablation is still single-seed `cluster-CV` only; its
`family-CV` line stays `pending` until someone runs `.venv/bin/python src/evaluate.py`
against it.

Read the family number as a floor, not as the honest score: holding out Picornaviridae
leaves **3** active sequences for myotubes and **3** for T cells on the training side, so
for two of the three cell types the protocol asks for a phenotype the model has three
examples of.

---

## 2026-12-20 10:30 — Inference picks its own configuration (`src/select_best.py`), both protocols, 5 seeds

```
incumbent  m0, shipped A+G composition     cluster 34.360 +/- 0.18   family 16.865 +/- 1.29
selected   m0 + hepa specialist @ 0.5      cluster 34.579 +/- 0.20   family 17.996 +/- 1.22
                                           margin  +0.220            +1.131
```

what changed: not the model — **who chooses it**. Both inference scripts used to ship one
hard-coded configuration, the one that happened to be best when the weights were written.
`src/select_best.py` turns that into a measurement: every candidate we have is scored out of
fold, on both protocols, with this repository's scorer and folds, and the submission is the
winner of that table. `src/predict.py` and the new `src/predict_bonus.py` call it before
predicting and print the table. `--no-select` restores the fixed configuration.

The gate is the one in [`06-architecture-of-record.md`](06-architecture-of-record.md) §3:
at least as good on **both** protocols, better on one, by more than 0.05. Ties go to the
incumbent, so seed noise never changes the submission. A candidate with an OOF matrix but no
weights on disk is ranked and printed but can never be selected — it would name a submission
we cannot produce.

**Independent confirmation of tonight's lane.** The table recomputes every branch from its
tracked matrices and reproduces the feature/multi-task lane's own numbers to the decimal:
`pooled_mt` 35.18 / 15.39, `pooled_mt_motifs` 35.20 / 15.70, `feat_motifs` 34.78 / 16.77,
`feat_junction` 34.27 / 17.33, `hepa_oof_feat` 35.00 / 16.12, M2 21.14 / 6.67, baseline
34.36 / 16.87. Two scorers written by different hands agree, which is the check
`src/check_oof.py` exists for.

**What actually won, and why it is not a new model.** The only configuration that beats m0
on both protocols with weights on disk is m0 with the hepa specialist's *ranking* mixed into
the hepa column. The mix is done in rank space and the column is then mapped back onto its own
sorted values, so it keeps m0's exact multiset of numbers: the amplitude `s = 0.20` was derived
for is untouched, block 3 cannot move, and only the order — blocks 1, 2 and 4 — changes. On a
40-row dry run: mtubes and tcell bit-identical to `--no-select`, hepa the same multiset with
30 of 40 ranks changed. Weight 0.5 wins on a maximin rule over {0.25, 0.5, 0.75, 1.0}; all four
beat the incumbent on both protocols and the spread between them is inside seed noise, so the
choice among them is not worth defending — the choice *against the incumbent* is.

**The expensive thing this makes visible.** `50/50 feat_motifs + pooled_mt_motifs` scores
35.569 +/- 0.11 on cluster, the best runnable-looking total in the table, and
`feat_junction` has the best family total of the non-m0 branches at 17.331 +/- 0.91. Neither
can be submitted: no serialised weights. That is now a printed line in the table rather than
something you have to know.

verdict: **keep.** The submitted configuration is a measurement from here on. Quote the
selected row with both protocols and the seed spread, never one number.

---

## 2026-12-20 03:46 — Combination: `pooled_mt` + Tier-A motifs (`src/branch_hepa_coupled.py --mode pooled_mt --motifs`), all 3 protocols, 5 seeds

```
cluster-CV:  B1 13.33  B2  5.51  B3  0.00  B4 16.36  total 35.20 +/- 0.40  (5 seeds, honest inner-ES)
family-CV:   B1  4.05  B2  2.89  B3  0.00  B4  8.76  total 15.70 +/- 0.87  (5 seeds, honest inner-ES)
lofo-CV:     B1  4.21  B2  2.93  B3  0.00  B4  9.12  total 16.26 +/- 0.79  (5 seeds, honest inner-ES)
```
OOFs: per-seed `artifacts/oof_pooled_mt_motifs_{cluster,family,lofo}_seed42..46.npy` and 5-seed
ensembles `artifacts/oof_pooled_mt_motifs_{cluster,family,lofo}.npy` (plus 5-seed ensemble OOFs
for `feat_motifs`, `hepa_oof_feat`, `pooled_mt`), all validated with `src/check_oof.py`.
Baseline (honest inner-ES, 5 seeds): `cluster-CV 34.36 +/- 0.18`, `family-CV 16.87 +/- 1.29`, `lofo-CV 17.27 +/- 1.25`.

what changed: combined the two cleanest winners from tonight's ablations — pooled multi-task
LightGBM (`pooled_mt`) on top of the frozen 2117 base features plus the 16 Tier-A hepatocyte-axis
motif features (`src/features_motifs.py`, total 2133 features, zero extra inference latency).

Per-cell breakdown (5-seed mean):
- `cluster`: mtubes B1 3.37 / rho +0.167±0.037, tcell B1 5.11 / rho **+0.333±0.031** (base +0.289), hepa B1 4.84 / rho +0.419±0.007. Highest single-model 5-seed cluster mean (**35.20**, **+0.84** over 34.36).
- `family`: mtubes B1 0.23 / rho +0.075±0.019, tcell B1 1.03 / rho −0.225±0.072, hepa B1 2.79 / rho +0.406±0.018. Adding Tier-A motifs lifted `pooled_mt` on `family` by +0.31 total (15.39 → 15.70) and +0.28 on B2 (2.61 → **2.89**, above baseline 2.85).
- `lofo`: mtubes B1 0.22 / rho +0.075±0.019, tcell B1 1.07 / rho −0.225±0.072, hepa B1 2.92 / rho +0.413±0.016 (B2 **2.93** vs base 2.91).

5-seed ensemble blend summary (all honest inner-ES, 5 seeds averaged per branch):

| Ensemble (5-seed mean per branch) | `cluster` total (B1/B2/B4) | `cluster hepa_rho` | `family` total (B1/B2/B4) | **`family hepa_rho`** |
|---|---:|---:|---:|---:|
| Base (`evaluate.py`) | 35.25 (13.18 / 5.68 / 16.38) | +0.467 | 17.34 (4.93 / 2.94 / 9.47) | +0.429 |
| `feat_motifs` (+16 Tier-A) | 35.72 (13.41 / 5.91 / 16.40) | +0.472 | 17.23 (4.74 / 3.06 / 9.43) | +0.435 |
| `hepa_oof_feat` | 35.95 (13.49 / 6.01 / 16.45) | +0.475 | 16.67 (4.25 / 2.99 / 9.42) | +0.437 |
| `pooled_mt_motifs` | 36.08 (13.60 / 5.88 / 16.59) | +0.447 | 16.48 (4.40 / 3.11 / 8.96) | +0.440 |
| **50/50 `feat_motifs + pooled_mt_motifs`** | **36.11** (13.58 / 5.97 / 16.56) | +0.469 | 17.11 (4.71 / **3.14** / 9.26) | **+0.449** |
| **3-way `feat_motifs + hepa_oof_feat + pooled_mt_motifs`** | **36.20** (13.59 / **6.03** / 16.58) | +0.473 | 17.02 (4.56 / 3.10 / 9.35) | **+0.447** |
| 50/50 `base + pooled_mt_motifs` (`lofo`) | — | — | `lofo` 17.66 (4.88 / **3.17** / 9.61) | **`lofo` +0.458** (vs +0.441) |

verdict: **keep and recommend for the final CPU stack.** `50/50 feat_motifs + pooled_mt_motifs`
(all CPU LightGBM, zero GPU/AGPL dependencies, only +16 fast sequence features) gains **+0.86** on
5-seed `cluster` (35.25 → **36.11**, or **36.20** with `hepa_oof_feat`) while setting our highest
strictly certified `family hepa_rho` (**+0.449** vs +0.429, +0.020) and `family B2` (**3.14** vs 2.94).

---

## 2026-12-20 03:21 — Priority 4: 3'-end high-res bins & backsplice-junction (`src/features_3p_junction.py`, +42 cols), both protocols, 5 seeds

```
cluster-CV:  B1 13.13  B2  5.18  B3  0.00  B4 15.96  total 34.27 +/- 0.20  (5 seeds, honest inner-ES)
family-CV:   B1  5.10  B2  2.83  B3  0.00  B4  9.41  total 17.33 +/- 0.91  (5 seeds, honest inner-ES)
```
`src/branch_newfeat.py --junction`, OOFs in `artifacts/oof_feat_junction_{cluster,family}_seed42..46.npy`.
Baseline (honest inner-ES, 5 seeds): `cluster-CV 34.36 +/- 0.18`, `family-CV 16.87 +/- 1.29`.

what changed: new sequence-only module `src/features_3p_junction.py` (+42 columns, 0.88s on 1686
seqs): five 20-nt bins over the last 100 nt (`pyr`, `gc`, `t`, `runCT`), last-50 contrasts &
3'-proximal PPT/ATG/Kozak geometry, backsplice wrap-around window `s[-20:]+s[:20]` (including
junction-spanning `runCT` gain), and 5'-to-3' antiparallel panhandle base-pairing scores.

Per-cell breakdown (5-seed mean):
- `cluster`: mtubes B1 3.23 / rho +0.139±0.015, tcell B1 5.01 / rho +0.264±0.020, hepa B1 4.89 / rho **+0.461±0.008** (highest and tightest cluster `hepa_rho`, base +0.453±0.014). 5-seed ensemble: 35.12 vs base 35.25.
- `family`: mtubes B1 0.19 / rho +0.057±0.037, tcell B1 1.29 / rho −0.293±0.041, hepa B1 3.62 / rho +0.413±0.012. Highest standalone family total so far (**17.33 ± 0.91**, 5-seed ens **17.85** vs base 17.34; B1 +0.25, B4 +0.24), though within 1σ of the ±1.29 family noise and neutral on certified `hepa_rho`.

verdict: **mixed (keep as optional family-diversity feature / blend component, not a standalone cluster win).** +0.46 family (+0.51 5-seed ens) and tightest cluster `hepa_rho` (+0.461), but −0.09 cluster total due to slightly lower mtubes/tcell B2.

---

## 2026-12-20 03:05 — Priority 3: local 20-nt dinucleotide-normalised window grid (`src/features_local.py`, +80 cols), both protocols, 5 seeds

```
cluster-CV:  B1 13.00  B2  5.47  B3  0.00  B4 15.94  total 34.41 +/- 0.30  (5 seeds, honest inner-ES)
family-CV:   B1  4.59  B2  2.89  B3  0.00  B4  9.23  total 16.72 +/- 0.62  (5 seeds, honest inner-ES)
```
`src/branch_newfeat.py --local`, OOFs in `artifacts/oof_feat_local_{cluster,family}_seed42..46.npy`.
Baseline (honest inner-ES, 5 seeds): `cluster-CV 34.36 +/- 0.18`, `family-CV 16.87 +/- 1.29`.

what changed: audited and hardened `src/features_local.py` (fixed `searchsorted` CDF upper-bound
edge case, short-seq guard, length-invariant regex density ratio, 5 dinucleotide-preserving Markov
surrogates per sequence; +80 columns: 10 quantities × 20-nt/step-10 windows × raw aggregates +
`log2(O/E)` against each sequence's own dinucleotide background).

Per-cell breakdown (5-seed mean):
- `cluster`: mtubes B1 3.12 / rho +0.164±0.038, tcell B1 5.04 / rho +0.293±0.026, hepa B1 4.85 / rho +0.455±0.018. 5-seed ensemble: 35.40 vs base 35.25 (+0.15).
- `family`: mtubes B1 0.15 / rho +0.068±0.023, tcell B1 0.77 / rho −0.298±0.041, hepa B1 3.66 / rho +0.414±0.015 (base +0.415±0.016). 5-seed ensemble: 17.26 vs base 17.34.
- Interpretation: clean null result on both protocols (+0.05 cluster, −0.15 family, zero lift on certified `hepa_rho`). Adding 80 local window columns on top of 2117 base features does not beat sampling dilution on 1686 rows.

verdict: **drop.** Measured neutral/null across 5 seeds on both protocols; not worth +80 columns.

---

## 2026-12-20 02:49 — Priority 2: Tier-A motifs (`src/features_motifs.py`, +16 cols), both protocols, 5 seeds

```
cluster-CV:  B1 13.20  B2  5.61  B3  0.00  B4 15.97  total 34.78 +/- 0.29  (5 seeds, honest inner-ES)
family-CV:   B1  4.70  B2  2.95  B3  0.00  B4  9.13  total 16.77 +/- 0.92  (5 seeds, honest inner-ES)
```
`src/branch_newfeat.py --motifs`, OOFs in `artifacts/oof_feat_motifs_{cluster,family}_seed42..46.npy`.
Baseline (honest inner-ES, 5 seeds): `cluster-CV 34.36 +/- 0.18`, `family-CV 16.87 +/- 1.29`.

what changed: audited and hardened `src/features_motifs.py` (+16 columns: `(CCT){2,}`, `(CCT){3,}`,
`CCT` tandem-unit ladder stats, `ACACTCC` miR-122 globally & in first 60 nt, and PCBP SELEX
`C{3,}N{1,10}C{3,}N{1,10}C{3,}`; zero inference latency, sequence-only), evaluated with honest
inner-ES LightGBM on top of the frozen 2117 base features.

Per-cell breakdown (5-seed mean):
- `cluster`: mtubes B1 3.24 / rho +0.172±0.025 (base 3.15 / +0.156), tcell B1 5.03 / rho +0.308±0.024 (base 5.00 / +0.289), hepa B1 4.93 / rho +0.455±0.013 (base 4.87 / +0.453). 5-seed ensemble: **35.72** vs base 35.25 (**+0.47**).
- `family`: mtubes B1 0.13 / rho +0.072±0.020, tcell B1 0.92 / rho −0.286±0.059, hepa B1 3.64 / rho **+0.420±0.013** (base +0.415±0.016). Block 2 improved on both protocols (+0.22 cluster, +0.10 family). 5-seed ensemble: 17.23 vs base 17.34.

verdict: **keep.** Clean **+0.42** cluster-CV (+0.47 5-seed ens), +0.10 family B2 and slightly higher certified `hepa_rho` (+0.420 vs +0.415), zero cost, 16 compact columns.

---

## 2026-12-20 02:33 — Priority 1B: pooled multi-task LightGBM (`pooled_mt`), both protocols, 5 seeds

```
cluster-CV:  B1 13.28  B2  5.55  B3  0.00  B4 16.36  total 35.18 +/- 0.22  (5 seeds, honest inner-ES)
family-CV:   B1  4.10  B2  2.61  B3  0.00  B4  8.68  total 15.39 +/- 1.09  (5 seeds, honest inner-ES)
```
`src/branch_hepa_coupled.py --mode pooled_mt`, OOFs in `artifacts/oof_pooled_mt_{cluster,family}_seed42..46.npy`.
Baseline (honest inner-ES, 5 seeds): `cluster-CV 34.36 +/- 0.18`, `family-CV 16.87 +/- 1.29`.

what changed: single multi-task LightGBM (`num_leaves=63`, `min_data_in_leaf=30`) trained on
the stacked long table `(X, cell_onehot)` across all `CELLS` (symmetric, cell-type parameterized),
with sequence-level inner 80/20 early stopping so all cells of a sequence stay together.

Per-cell breakdown (5-seed mean):
- `cluster`: mtubes B1 3.31 / rho +0.177±0.014, tcell B1 5.07 / rho +0.323±0.014 (base +0.289), hepa B1 4.90 / rho +0.424±0.009 (base +0.453). Biggest single gain is **B4 +0.41** (15.95 → **16.36**).
- `family`: mtubes B1 0.13 / rho +0.022±0.024, tcell B1 0.87 / rho −0.291±0.031, hepa B1 3.11 / rho +0.409±0.008.
- 5-seed ensemble & blend with `oof_feat`:
  - `cluster` 5-seed ens: base `35.25` → `oof_feat` `35.95` → `pooled_mt` **`36.09`** → **50/50 `oof_feat + pooled_mt` = `36.26`** (**+1.01** over base 5-seed ens; B1 13.62, B2 6.03, B4 16.61, `hepa_rho +0.471`).
  - `family` 5-seed ens: base `17.34` (`hepa_rho +0.429`) → `pooled_mt` `16.06` (`hepa_rho +0.440`) → 50/50 `oof_feat + pooled_mt` `16.52` (**`hepa_rho +0.446`**, +0.017 on the only strictly certified axis; 3-way avg `16.87`, `hepa_rho +0.444`).

verdict: **keep `pooled_mt` (especially blended 50/50 with `oof_feat` or base).** Strongest cluster-CV gain so far (**+0.82** single-seed mean, **+1.01** ensemble with `oof_feat`), and lifts 5-seed ensemble `hepa_rho` under `family` from `+0.429` to **`+0.446`**; standalone family total dips −1.48 due to weaker fold-0 B1/B4.

---

## 2026-12-20 02:08 — Priority 1A: hepatocyte-coupled heads (`oof_feat`), both protocols, 5 seeds

```
cluster-CV:  B1 13.27  B2  5.70  B3  0.00  B4 16.03  total 35.00 +/- 0.16  (5 seeds, honest inner-ES)
family-CV:   B1  4.16  B2  2.92  B3  0.00  B4  9.04  total 16.12 +/- 0.83  (5 seeds, honest inner-ES)
```
`src/branch_hepa_coupled.py --mode oof_feat`, OOFs in `artifacts/oof_hepa_oof_feat_{cluster,family}_seed42..46.npy`.
Baseline (honest inner-ES, 5 seeds): `cluster-CV 34.36 +/- 0.18`, `family-CV 16.87 +/- 1.29`.

what changed: inside each outer fold, fit an inner 5-fold CV of the anchor (`hepa`) head on the
outer training rows to produce leak-free `oof_pred_hepa`, and pass it as 1 extra feature to the
non-anchor (`mtubes`, `tcell`) heads (using the outer `hepa` model's predictions on the validation
fold). Anchor `hepa` head itself is unchanged.

Per-cell breakdown (5-seed mean):
- `cluster`: mtubes B1 3.25 / rho +0.183±0.037 (base 3.15 / +0.156), tcell B1 5.13 / rho +0.308±0.017 (base 5.00 / +0.289), hepa B1 4.89 / rho +0.459±0.006 (base 4.87 / +0.453). 5-seed ensemble: **35.95** vs base 35.25 (**+0.70**, B2 5.68 → 6.01).
- `family`: mtubes B1 0.22 / rho +0.065±0.019 (base 0.12 / +0.060), tcell B1 0.42 / rho −0.237±0.049 (base 1.00 / −0.273), hepa B1 3.52 / rho +0.422±0.010 (base 3.73 / +0.415). 5-seed ensemble: 16.67 vs base 17.34.
- Interpretation: on `cluster`, coupling via `oof_pred_hepa` gives a genuine **+0.64 (>3.5σ)** boost across all blocks (biggest gain in B2: +0.31). On `family`, because fold 0 still has only 3 non-Picorna training actives for `tcell`/`mtubes` while `hepa` is negatively correlated with them across families, LightGBM slightly lowers `tcell` B1 (1.00 → 0.42) while nudging B2 up (+0.07) — net −0.75 is within the ±1.29 family seed noise.

verdict: **keep as a strong cluster-CV gain (+0.64, 5 seeds), neutral/within-1σ on family-CV.** Testing `pooled_mt` next to see if shared multi-task trees also lift `family`.

---

## 2026-12-20 01:20 — M2, multi-task dilated CNN over raw sequence, both protocols, 5 seeds

```
cluster-CV:  B1  9.03  B2  2.31  B3  0.00  B4  9.79  total 21.14 +/- 0.53  (5 seeds, honest inner-ES)
family-CV:   B1  2.06  B2  1.45  B3  0.00  B4  3.15  total  6.67 +/- 5.24  (5 seeds, honest inner-ES)
```
Merged from `origin/m2-results` (`artifacts/oof_m2_{cluster,family}_seed42..46.npy`, 10 files, all finite).
Baseline (honest inner-ES, 5 seeds): `cluster-CV 34.36 +/- 0.18`, `family-CV 16.87 +/- 1.29`.

what changed: `work/gpu/m2_cnn.py` (5-layer dilated Conv1d width 128, masked mean+max+loglen pooling,
shared `mu` + zero-sum `delta_c` head, AdamW + OneCycleLR, 60 epochs, inner 85/15 early stopping,
L4 GPU in Colab).

Per-cell breakdown (5-seed mean, and 5-seed ensemble):
- `cluster`: mtubes B1 3.02 / rho +0.131±0.043, tcell B1 4.63 / rho +0.223±0.033, **hepa B1 1.38 / rho +0.031±0.026** (vs baseline hepa B1 4.87 / rho +0.453±0.014). 5-seed ensemble: 23.25 (base ens: 35.25).
- `family`: mtubes B1 0.84 / rho +0.111±0.105, tcell B1 0.85 / rho +0.074±0.075, **hepa B1 0.37 / rho +0.016±0.058** (5-seed ensemble hepa rho = **−0.026**; per-fold +0.017, −0.027, −0.116, +0.089, +0.060 — pure noise, vs baseline hepa rho +0.415±0.016).
- Root cause: M2 collapsed on hepatocytes (`pred_std` 0.266 cluster / 0.099 family vs 2.24 / 2.44 on mtubes/tcell) and mostly tracked sequence length (`rho_with_len` +0.46/+0.53/−0.28).

Blend trap check (z-matched onto honest baseline 5-seed mean):
- `cluster`: w=0.0 -> 35.25, w=0.1 -> 35.21, w=0.2 -> 35.03, w=0.4 -> 34.14 (hurts everywhere; hepa rho 0.467 -> 0.370).
- `family`: w=0.0 -> 17.34, w=0.2 -> 19.54, w=0.4 -> 20.74 — **artifact, do NOT trust**: `hepa_rho` (the ONLY certified family metric) *collapses* from +0.429 to +0.310. The apparent gain comes solely from replacing the degenerate 3-active fold-0 mtubes/tcell predictions with length-tracking CNN outputs.

verdict: **reject M2 standalone and do not blend.** Worse than length-only (29.75 cluster) and zero signal on the only strictly certified axis (hepatocytes).

---

## 2026-12-20 06:00 — ансамбль підключено до predict.py; калібрування перевиведене під суміш

Не нова модель. Три нові гілки доведені з OOF-матриць до стану, в якому вони дають бали на
здачі — те, чого M4 досі не має.

```
artifacts/branches.json     lgbm + rank + delta, ваги 1/1/1, zscore на кожній
artifacts/rank/             3 бустери LGBMRanker, 3.6 МБ, локально
artifacts/delta/            3 бустери на Δlog2, 3.0 МБ, локально
artifacts/final/calibration.json   s: 0.20 -> 0.29
```

`src/predict.py --list-branches` — три READY. `--self-test` PASSED, повторний прогін
побайтово ідентичний. `src/validate_submission.py --replay` на 300 реальних
послідовностях — **VALID, повтор побайтово ідентичний**.

**Склад обрано по OOF на обох протоколах, ваги не підбиралися:**

| | cluster | family |
|---|---:|---:|
| M0, як було | 36.45 | 16.65 |
| **lgbm+rank+delta** | **36.72** | **27.33** |

CNN лишили поза складом: виміряно +0.10 family і −0.35 cluster. `src/branch_cnn.py` має
об'єкт гілки і зареєстрований вид `cnn`, щоб рішення лишалось правкою одного рядка JSON,
але **фінального чекпойнта немає навмисно** — `fit_fold` повертає прогнози, а не модель, і
функція, що вдає тренування й падає, гірша за її відсутність. `available()` каже це прямо.

### Калібрування НЕ успадковується від окремої гілки — заміряно, а не припущено

Пастка, яку варто знати всім: `zscore: true` нормує кожну гілку до std 1, а усереднення
трьох не до кінця корельованих гілок розкид **звужує**.

| | std серед активних | оптимум `ρ·R_hi` | |
|---|---|---|---|
| лише `lightgbm`, `s = 0.20` | 0.159/0.226/0.128 | 0.120/0.267/0.195 | майже в точці |
| `lgbm+rank+delta`, `s = 0.24` | 0.107/0.117/0.159 | 0.161/0.269/0.198 | **0.44–0.80 від оптимуму** |
| `lgbm+rank+delta`, `s = 0.29` | 0.129/0.142/0.192 | 0.161/0.269/0.198 | 0.53–0.97, максимін |

Проєкція блоку 3 по сітці спільного `s` (поклітинні заборонені — ламають блок 4):
1.65 / 1.06 при 0.24, **1.76 / 1.06 при 0.29**, 1.80 / 0.99 при 0.34, 1.44 / 0.72 при 0.48
(перше число — під cluster-ρ суміші, друге — під family-ρ). Плато між 0.27 і 0.34, узято
0.29 як максимін. Виміряна амплітуда береться з **реального прогону `predict.py`**, бо
OOF-матриці z-match'нуті до моментів `oof_variantA.npy` і в 2–6 разів стисліші за вихід
пайплайна.

Перевірено, що блок 4 не занулиться: `std(Δ)` = 0.177 / 0.434 / 0.453 по трьох парах,
вихід скінченний і строго додатний.

what changed: `src/branch_rank.py` (+`fit_final`, `RankBranch`, `DeltaBranch`, фабрики),
`src/branch_cnn.py` (+`CnnBranch`), `src/predict.py` (зареєстровані види `rank`, `delta`,
`cnn`), `artifacts/branches.json` (новий), `artifacts/{rank,delta}/`,
`artifacts/final/calibration.json` (`s`), `src/fit_final.py` (`S_SHARED`),
`harness/ml/05-branch-interface.md` (попередження про калібрування).
Попередній `calibration.json` — у git-історії.
verdict: **готове до здачі.** Лишається: сіди 43/44 для правила 6, і бонусний `hepa` CSV
через `src/bonus.py` (його склад ці зміни не чіпали).

---

## 2026-12-20 03:20 — плани B і D: рангова ціль, Δ-моделі та CNN; інверсія tcell знята

Три нові гілки за одну сесію, усі на спільних фолдах `artifacts/folds.npz`, сід 42, один сід —
правило 6 ще не виконане. Плани: [`../team/06-plan-B-multitask-cnn.md`](../team/06-plan-B-multitask-cnn.md),
[`../team/08-plan-D-rank-objective.md`](../team/08-plan-D-rank-objective.md). Підстава, чому
взялися саме за ці три, і чому решта важелів вичерпана —
[`06-plateau-diagnosis.md`](06-plateau-diagnosis.md).

```
oof_rank_cluster   B1 12.54  B2 8.36  B3 0.00  B4 11.59  total 32.50   (src/branch_rank.py, LGBMRanker)
oof_rank_family    B1  9.48  B2 2.47  B3 0.00  B4 10.19  total 22.15
oof_delta_cluster  B1 11.55  B2 2.88  B3 0.00  B4 16.70  total 31.13   (Δ-моделі + sum-zero)
oof_delta_family   B1  8.19  B2 5.71  B3 0.00  B4  9.62  total 23.51
oof_cnn_family     B1  2.14  B2 2.68  B3 0.00  B4  3.57  total  8.38   (src/branch_cnn.py, після пофолдної z-норми)
```

Усі переміряні `src/check_oof.py`, власні цифри гілок не читалися. **`leak_probe` PASS на обох
family-матрицях плану D**: 22.15 — це 68% свого cluster-двійника, 23.51 — 76%, проти очікуваних
53%. Вони деградують під строгим сплітом так, як деградує чесна модель, тільки повільніше, і
саме в цьому сенс.

**Жодна з трьох не б'є M0 соло. Беремо їх за те, у чому вони рекордні.**

| | рекорд | попередній рекорд |
|---|---|---|
| `oof_rank_cluster` | **B2 = 8.36** | branch G 7.49, M0 6.79 |
| `oof_delta_cluster` | **B4 = 16.70** | SAR-LGB 16.60, M0 16.14 |
| `oof_delta_family` | **total 23.51** | A+frozen RNA-FM 19.88 |
| `oof_cnn_family` | **tcell ρ +0.235, mtubes ρ +0.206** | M4 +0.133; решта від'ємні |

### Суміші з фіксованими рівними вагами — нічого не підбирається

| | cluster | family |
|---|---:|---:|
| база (M0 / branch A) | 36.45 | 18.09 |
| попередній найкращий бленд у проєкті | 36.45 | 20.83 |
| `M0 + RANK + DLT` | **36.72** | — |
| `A + RANK + DLT` | — | 27.33 |
| **`RANK + DLT + CNN`** | — | **29.04** |

ρ серед активних у `RANK+DLT+CNN` під family: **+0.341 / +0.332 / +0.352** проти
branch A **+0.012 / −0.252 / +0.393**. **Інверсія tcell знята** — та сама, яку
[`04-s4-frozen-rnafm-embeddings.md`](04-s4-frozen-rnafm-embeddings.md) назвав найгострішою
відкритою проблемою проєкту. Усі три клітини вперше додатні й приблизно рівні.

### Що з цього чесне, а що ні

**Вкладена перевірка жадібного стека: він не генералізується під family.** Склад обирався на
чотирьох фолдах і застосовувався до п'ятого: оптимістичний жадібний дає 30.28, вкладений —
**17.43**, тобто гірше за базу. Причина видна в складах: на фолді 0 (відкладена Picornaviridae)
обирається `{A, FRZ, SARL×4}`, на фолдах 1–4 — `{RANK×10, DLT×7, M4×2}`. Процедура відбору
нестабільна, бо фолд 0 — це 42% даних і майже всі активні.

**Тому в здачу йдуть фіксовані рівні ваги, а не підібрані.** Під cluster вкладений жадібний
(36.77) і фіксована рівна суміш (36.72) збігаються, тож там відбір нічого не ламає; під family
фіксована суміш — єдина, якій можна вірити.

Залишковий відбір, який чесно визнаю: трьох учасників суміші обрано після того, як я побачив
їхні одиночні бали. Ваги не підбиралися, але вибір складу — це теж ступінь свободи, і на
восьми кандидатах він коштує частку бала.

### Про CNN окремо

Соло вона погана (8.38) і сама по собі не їде. Тримаємо за ортогональність: hepa ρ у неї 0.004,
через що валиться B4, зате mtubes і tcell — найкращі в проєкті під family. Поколонкові проби
(CNN лише в стовпці mtubes і tcell, решта з base3) дають 28.33 при w=0.2 — нижче за рівну
суміш трьох, тож ускладнення не окупилось.

Виявлений і виправлений баг складання: пофолдні прогнози поверталися з шкали кожного фолда
окремо (`mu`, `sd` з його тренувальної частини), і під family ці шкали різняться настільки,
що глобальне ранжування розсипалось — 4.87 глобально проти 12.16 всередині фолдів. Пофолдна
z-нормалізація перед складанням повертає 8.38. **Будь-яка гілка, що стандартизує ціль у межах
фолда, має цю ваду; branch A її не має, бо LightGBM вчить сирий log2.**

what changed: `src/branch_rank.py` (LGBMRanker з градуйованою релевантністю + Δ-моделі з
sum-zero розкладом), `src/branch_cnn.py` (dilated 1D-CNN, 5 блоків, маскований пулінг,
3+3+3 голови, вибір чекпойнта по B1+B2+B4), `artifacts/punp_train.npy` (профіль
p_unpaired по позиціях, `work/cnn/make_punp.py`). `torch==2.8.0` доданий у `.venv` —
саме ця версія, бо `multimolecule` не імпортується з новішою.
verdict: **брати RANK і DLT в обидва протоколи, CNN — у family-суміш.** Рівні ваги,
не підібрані. Треба сіди 43/44, щоб число стало звітним за правилом 6.

---

## 2026-12-20 02:00 — the bonus had the same early-stopping leak; fixed and measured

```
## 2026-12-20 02:00 — hepa bonus, early stopping moved off the held-out fold
cluster-CV:  B1 1.96  B2 1.57  B3 0.06  total 3.590  (1 seed, 42)   was 3.888 leaky
family-CV:   B1 1.80  B2 1.19  B3 0.00  total 2.989  (1 seed, 42)   was 2.968 leaky
what changed: _fit_stages early-stops on an inner 80/20 split of the fold's training rows
verdict: keep the fix; requote the bonus as 3.59 / 2.99
```

The 01:30 audit entry found this in `evaluate.py`, `baseline.py`, `variant_g.py` and
`length_check.py`. `bonus.py` had it too, in all three heads, and neither my branch nor the
team's had fixed it there. Same seed, same folds, same features, one change.

**Cost: -0.298 on cluster, nothing on family.** The breakdown says where it came from: the
leak was worth only 0.036 of block 1 but moved rho from 0.525 to 0.559, and blocks 2 and 3
both read rho. That is the expected shape -- round counts chosen by watching the held-out
labels buy ordering on exactly those rows. On the family protocol the folds are hard enough
that there was nothing to steal (2.968 -> 2.989, inside the +/-0.014 seed spread).

Relative to the main model's measured inflation (-0.59 of 35.22 on cluster, -1.7 %), the
bonus loses 7.7 % of its score. The bonus rests almost entirely on rho, and rho is what the
leak inflated.

One seed, not three: measured at 02:00 with nine hours to freeze, and -0.298 is about three
times the cluster seed spread, so the sign and the rough size are not in doubt. The family
figure, at 1.5 sigma, is "no change" rather than "+0.021".

**The shipped weights still use the leaky round counts** (full=436, clf=81, act=351, the
medians of the old CV). Deliberate: a refit was offered and declined at 02:00, close to
freeze. Inference does not depend on early stopping, so the submission is sound; the round
counts are probably a little large.

what changed: `_fit_stages` early-stops on an inner split; `work/m5b/honest_es.py` added.
verdict: **quote 3.59 cluster / 2.99 family.**

---

## 2026-12-20 02:40 — the T-cell inversion is one fold, and the family protocol cannot measure two of our three cell types

Prompted by a research note asking whether the per-fold active counts made the myotube figure
meaningful, I counted them. They do not, and the finding is larger than the question.

Held-out actives per fold under `family`:

| fold | rows | mtubes | tcell | hepa |
|---|---:|---:|---:|---:|
| 0 (Picornaviridae) | 706 | **204** | **297** | 254 |
| 1 | 245 | 1 | 1 | 144 |
| 2 | 245 | 0 | 0 | 162 |
| 3 | 245 | 2 | 2 | 163 |
| 4 | 245 | 0 | 0 | 172 |

For myotubes and T-cells, **four of five folds are empty**. Three actives in total across 980
rows. So the OOF vector that blocks 1 and 2 are scored on is, for those two cell types,
produced almost entirely by a single model: the one that holds out Picornaviridae and is
therefore trained on **3** myotube actives and **3** T-cell actives.

Decomposing rho among actives by fold (seed 42) confirms it exactly:

```
mtubes  overall +0.020   fold 0 +0.012   folds 1-4: n = 1, 0, 2, 0 — undefined
tcell   overall -0.282   fold 0 -0.291   folds 1-4: n = 1, 0, 2, 0 — undefined
hepa    overall +0.434   fold 0 +0.350   fold 1 +0.484  2 +0.468  3 +0.495  4 +0.498
```

Hepatocytes are the opposite picture: every fold is populated and every fold agrees, +0.35 to
+0.50. That is a real, family-independent signal, and it is the one part of our model that the
strict protocol actually certifies.

**So "rho inverts to -0.28 under family CV" is not five folds agreeing. It is one fold, and
four that contain no data.** I have quoted that number to the team repeatedly as a property of
the data; it is a property of one degenerate split. The tripled seed variance reported an hour
ago has the same root — one fold carries everything.

**The mechanism, now measured rather than guessed.** On fold 0's 297 T-cell actives:

| | `family` | `cluster` |
|---|---:|---:|
| predicted T vs true T | **-0.291** | +0.313 |
| predicted T vs predicted hepa | -0.431 | -0.357 |
| **predicted hepa vs true T** | **+0.261** | -0.175 |
| true hepa vs true T | +0.099 | +0.099 |

Under `family`, the **hepatocyte** head ranks T-cell actives better (+0.261) than the T-cell
head does (-0.291) — a swing of 0.55. A head trained on three positives does not merely fail,
it produces a systematically inverted ranking, and with n = 297 that is far outside noise.
Under `cluster` the same substitution would hurt, so this is not a fix to apply blindly; it is
evidence about what the strict protocol is measuring.

**What this changes.**

1. `family`-CV blocks 1 and 2 for myotubes and T-cells measure one extreme scenario — a model
   with no picornaviral actives at all — not an average over five. Quote it as that.
2. The scenario never occurs at submission: the final model trains on all 1686 rows, with all
   207 myotube and 300 T-cell actives. Whether it is the right worst case depends entirely on
   whether the hidden benchmark contains Picornaviridae, which we do not know.
3. **16.87 is not a floor.** It is a hepatocyte measurement plus one degenerate fold. The
   honest statement is that under family-disjoint CV, myotube and T-cell ranking among actives
   is *unmeasurable with this data*, because 98.6% of their actives live in one family.
4. Hepatocyte performance is the part of our result that survives every test we have run.

Next diagnostic, cheap: rho against maximum Smith-Waterman similarity to training, instead of
two protocol labels. That turns an unanswerable "18 or 35?" into a curve, and the benchmark's
own similarity decides where we sit on it.

what changed: nothing in the code. Diagnostic only.
verdict: **stop quoting the T-cell inversion as a property of the data.** It is one fold with
three training positives. Hepatocytes carry the only family-independent signal we have.

---

## 2026-12-20 02:05 — the honest-early-stopping baseline, and a correction I owe the team

The recompute landed. Boosting rounds are now chosen on an inner 80/20 split of the training
rows; before, every evaluator handed the held-out fold to `lgb.early_stopping` as its
validation set, so the number of rounds was tuned on the data being scored.

| protocol | outer-fold ES (what we published) | inner-fold ES (honest) | change |
|---|---:|---:|---:|
| `cluster` | 35.42 ± 0.11 | **34.36 ± 0.18** | **-1.06** |
| `family` | 18.61 ± 0.46 | **16.87 ± 1.29** | **-1.74** |
| `lofo` | 19.04 ± 0.52 | **17.27 ± 1.25** | **-1.77** |

Per block under `cluster`: B1 13.32 -> 13.02, B2 5.76 -> 5.39, B4 16.35 -> 15.95. The loss is
spread across all three rather than concentrated, which is what a mild, pervasive optimism
looks like rather than one broken block.

**The correction.** I told the team twice that seed variance is negligible — "±0.11 against a
16-point protocol gap, so the variance lives in the protocol" — and used it to argue that
multi-seed reporting is a formality here. Under honest early stopping that is **false on the
strict protocols**: the spread tripled, to ±1.29 on `family` and ±1.25 on `lofo`, which is 7.6%
of the family mean. Individual family seeds now run 15.27 to 18.80, a range of 3.5 points.

Why: the leaky estimator pinned the round count to the fold being scored, which suppressed
seed-to-seed movement as well as inflating the score. It was not merely optimistic, it was
**artificially stable** — the worst combination, because a tight spread reads as a trustworthy
measurement. Anyone comparing two architectures on one strict-protocol seed is now reading
noise of about ±1.3, which is larger than most of the gains we have been chasing. Five seeds
on `family` is no longer a formality; it is the minimum for a claim.

My single-seed spot check in `work/cv/honest_es.py` pointed the right way but was imprecise:
it predicted -0.59 and -2.60 against the measured -1.06 and -1.74. One seed was not enough to
size the effect, which is the same lesson again.

**Relative comparisons survive.** Branch G's gain, the embedding deltas, the length ablation
and the circular block were all measured with the same procedure on both arms, so the bias
largely cancels in the difference. What must be requoted is every absolute figure.

Still carrying the leak, deliberately: `baseline.py`, `variant_g.py`, `length_check.py` (frozen
lanes whose published figures are paired comparisons) and the teammates' `branch_circ_bpp.py`.
Several team documents quote the superseded absolutes — `01-lanes-final-night.md`,
`04-resume-after-loss.md`, `05-handoff-2245-antigravity.md`, `06-plateau-diagnosis.md`,
`02-brief-s4-representation.md`. I have not edited other people's files; they need to know.

what changed: `src/evaluate.py` selects rounds on an inner split; `--outer-es` reproduces the
old behaviour for comparison.
verdict: **34.36 / 16.87 / 17.27 are the baseline any new feature must beat**, and a strict-protocol
claim needs five seeds.

---

## 2026-12-20 01:30 — an outside audit found a real leak in every score we have quoted

A feature audit done in another tool ([`05-feature-audit-20261219.md`](05-feature-audit-20261219.md),
script at `work/eda/feature_audit.py`) made three checkable claims. I reproduced its script and
tested the two substantive ones myself. **All three hold.** This is the most useful external
review we have had, and one of its findings invalidates numbers we have been quoting all night.

### 1. Outer-fold early stopping — confirmed, and it inflated every score

Every evaluator we wrote — `evaluate.py:50`, `baseline.py:57`, `variant_g.py:80`,
`length_check.py:49` — passes the held-out fold as LightGBM's `valid_sets`. So
`best_iteration` is chosen by watching the labels that same fold then contributes to the OOF
matrix. Selection on the test set, in the one place nobody looked.

Measured with round selection moved to an inner 80/20 split of each outer fold's *training*
rows, same features, same folds, same seed (`work/cv/honest_es.py`):

| Protocol | outer-fold ES (quoted) | inner-fold ES (honest) | cost |
|---|---:|---:|---:|
| `cluster` | 35.22 | 34.63 | **-0.59** |
| `family` | 18.78 | 16.18 | **-2.60** |

The inflation is four times larger on the strict protocol, which fits: when folds are hard, a
peek at the held-out labels buys more. **So the generalisation gap we measured is worse than
reported, not better** — honest cluster to honest family is 34.63 to 16.18, a gap of 18.5
rather than 16.4.

The audit's own honest family figure was 14.71, below my 16.18; it used the next saved fold as
the inner partition where I used a random 80/20 of training rows. Same direction, different
magnitude, and the difference is the inner-split scheme. Neither is authoritative; both say
several points.

**Paired comparisons are less affected than absolute scores.** Branch G's gain, the embedding
deltas and the length ablation were all measured under the same procedure on both arms, so
the bias largely cancels in the difference. The absolute totals are what must be requoted.

### 2. Pearson against Spearman in the coupling identity — confirmed, and operationally moot

`RMSE(rho) = R_hi * sqrt(1 - rho^2)` comes from minimising `a^2 + R_hi^2 - 2*a*R_hi*corr`,
and that `corr` is **Pearson**. I used the Spearman from block 2. The audit is right that
these are not interchangeable, and they do differ here: on the blend, Spearman 0.261 / 0.401 /
0.509 against Pearson 0.194 / 0.352 / 0.517.

Recomputed the shared scale with Pearson throughout. The optimum moves from 0.23 to **0.22**,
and the shipped 0.20 scores 1.37 against the optimum's 1.38:

```
s = 0.05 (old)  0.66 / 15      s = 0.20 (shipped)  1.37 / 15      s = 0.22 (optimum)  1.38 / 15
```

So the derivation used the wrong correlation and landed in the right place, because the two
agree closely in this range and the curve is flat. **`s = 0.20` stands; the reasoning in the
22:05 entry should be read as Pearson.** Worth fixing in the write-up, not in the model.

### 3. `open_frac` is a duplicate in different units — confirmed exactly

`paired_frac` counts non-dot characters, `open_frac` counts `(`. Every pair contributes one of
each, so `open_frac` is exactly half of `paired_frac`: residual `max|paired_frac - 2*open_frac|`
is **0** across all 1686 rows. It does not measure anything unpaired — `punp_mean` does. One of
our 2117 fields carries no information and a misleading name. Not changing it tonight: column
order is frozen for the shipped boosters, and the cost is one wasted feature, not a wrong
number.

### What reproduces

Every descriptive figure in the audit reproduces exactly from its own script: 1686 rows all
unique, lengths 300/619/1000, GC quartiles 0.229/0.420/0.485/0.509/0.673, Spearman(length, MFE)
-0.867, Picornaviridae 706 rows at median 721 nt against Flaviviridae 104 at 385. Its warning
is also fair: the structure cache is matched to the TSV **by row order only**, with no
fingerprint, so a reordered input would silently pair the wrong structures.

what changed: nothing in the pipeline. Three verified corrections to how we read our own numbers.
verdict: **requote absolute scores as honest-ES figures, or carry the caveat.** The leak is in
our code, not in the audit's reading of it.

---

## 2026-12-20 01:20 — hepa bonus: three feature hypotheses dead, two formula fixes real

```

## 2026-12-20 01:20 — hepa specialist: rank target on the actives head + block-3 in the mix objective
cluster-CV:  B1 2.00  B2 1.63  B3 0.18  total 3.807  (3 seeds, ±0.105)   [ensemble 3.880]
family-CV:   B1 1.61  B2 1.37  B3 0.00  total 2.982  (3 seeds, ±0.014)   [ensemble 3.046]
baseline, same pipeline, raw target + b1b2 objective:
cluster-CV:  B1 2.09  B2 1.52  B3 0.06  total 3.671  (3 seeds, ±0.066)   [ensemble 3.742]
family-CV:   B1 1.66  B2 1.29  B3 0.00  total 2.946  (3 seeds, ±0.078)   [ensemble 3.003]
what changed: actives head trained on normal scores; mix objective prices block 3
verdict: keep both
```

**Inflation caveat, added at 02:00 after merging the team's branch.** Every absolute number
in this entry was measured with LightGBM early stopping against the **held-out** fold
(`_fit_stages` passes the validation fold as `valid_sets`), which is the leak the 01:30 audit
entry documents for the other evaluators. It costs -0.59 on cluster and -2.60 on family for
the main model; `bonus.py` is **not yet fixed**, so 3.880 / 3.046 are upper bounds. The
paired comparisons in this entry survive -- both arms carry the same bias and it cancels in
the difference -- so "the features are zero" and "the objective fix is +0.136" still hold.
The shipped round counts (full=436, clf=81, act=351) are medians of leaky early stopping and
are therefore probably a little large.

Scale note: these are **bonus** points, blocks 1-3 only, 3 each, 9 total — not the 75-point
main scale. Seeds 42-44. `total` is the seed mean ± std as the log format requires; the
`ensemble` figure in brackets is the score of the seed-averaged prediction, which is what
ships, and it is consistently ~0.07 above the seed mean.

The bonus cell type is **hepa, confirmed**. Everything below is the specialist trained only
on `log2_hepa`, scored out of fold on both protocols, three seeds (42-44), ensemble of the
seeds' calibrated predictions. Bonus scale: blocks 1-3, 3 points each, 9 total.

### What was measured

| features | objective | cluster | family |
|---|---|---:|---:|
| base 2117 | b1b2 (old) | 3.742 | 3.003 |
| **base 2117** | **b1b2b3 (new)** | **3.836** | **3.036** |
| + 367 positional/geometric (`features_ext.py`) | b1b2b3 | 3.838 | — |
| + 121 bpp + circular (`features_struct2.py`) | b1b2b3 | 3.811 | 2.998 |
| + both (488) | b1b2b3 | 3.838 | 3.016 |
| **base, actives head on normal scores** | **b1b2b3** | **3.880** | **3.046** |

Both numbers in every row are ensembles; the seed means ± std for the baseline and the
shipped configuration are in the canonical block at the top of this entry.

### 1. Three feature groups, three zeros

Positional trinucleotides in five bins, local folding in 80-nt windows, polypyrimidine
tract geometry and its spacing to the nearest AUG, AUG/ORF statistics — **nothing**
(3.838 against 3.836). Then the bpp mining the Kaggle OpenVaccine write-ups name as their
largest single jump — per-position strongest partner, runner-up, margin, pairing entropy,
the distribution of pair *distances*, least accessible window — plus loop-type fractions
and **circular folding**, which matches the assay's actual topology and which no published
IRES model does: **also nothing** (3.811). Both together: nothing (3.838).

Seed spread is ±0.07, so these are not small gains, they are zeros. The reading: on 1598
sequences with 895 actives, LightGBM on 2117 features has already extracted what this
representation contains, and adding 121 or 488 correlated descriptors adds variance, not
signal. Note the shape of the failure — `ext` raised rho and lowered AP consistently across
seeds, which looked like a trade worth exploiting, and the hybrid never materialised
because the formula fix below captured the same trade more cheaply.

**Do not re-run these.** Both caches are on disk (`artifacts/ext_train.npy`,
`artifacts/struct2_train.npy`) and both are dead ends for this cell type.

### 2. The mix objective was pricing rho at half its value

The per-fold mix search maximised `block1 + block2`, documented as "block 3 is a
deterministic function of block 2's rho, so its uncalibrated value would only add noise".
True about the noise, wrong about the weight. At the optimal amplitude,
`block3 = 3k(1 - sqrt(1-rho^2))` with `k = R_hi/(R_hi-R_lo) = 1.478`, so

```
d(block3)/d(rho) = 3k·rho/sqrt(1-rho^2)   =  2.70  at rho 0.52
                                              4.34  at rho 0.70
```

A unit of rho is worth **5.70** points and the search priced it at 3.00, the same as a unit
of AP, which really is worth 3.00. The search therefore preferred the full-range head
where the actives head paid better. Adding the *projected* block 3 to the objective
(`b1b2b3`, `src/bonus.py::_merge_objective`) gives **+0.094 / +0.093 / +0.119** on the
three feature sets — replicated, same sign, same size, as the derivative predicts.
Internally it trades 0.08 of block 1 for 0.07 of block 2 and 0.10 of block 3.

On the family protocol it is +0.033 on base and -0.009 on struct2, i.e. flat: rho there is
0.45 and the weight on rho grows with rho, so the correction has less to work with.

**`fit_final` was fixed too.** It ran its own mix search with the old objective hard-coded,
so until this entry the shipped weights were not the configuration any logged number
referred to. `objective` is now a parameter of both the CV and the fit, defaulting to
`b1b2b3`.

### 2b. There is no block-to-block trade to make in the bonus, and that is structural

Asked directly: is it worth giving up block 1 or 2 to buy block 3? **No trade exists.**
Blocks 1 and 2 are rank statistics -- average precision and Spearman -- so they are
invariant under any strictly increasing affine map of the prediction. Block 3 is the only
one that reads absolute values. In the main task the amplitude is pinned down because
block 4 scores the range across cell types; **the bonus has no block 4**. So the scale is a
free parameter: it can be set to whatever maximises block 3 and blocks 1 and 2 do not move
by a single point.

This is why the mix objective mattered and a "trade-off search" would not have. The mix
weights `t` and `l` change the *ordering*, which is the one thing all three blocks share;
the scale does not. Two consequences worth keeping:

1. Any proposal of the form "sacrifice ranking to fit the magnitudes better" is confused on
   this task. Magnitudes are already free.
2. With the scale free and the calibration measured as optimal (next section), **block 3 is
   a deterministic function of rho alone**. Raising it means raising rho. There is no
   second lever.

### 3. The calibration has nothing left in it

Measured, not assumed: our RMSE among train actives is 0.3789 against **0.3784** for a
perfect affine calibration at the same rho. The headroom in calibration is 0.006 of a
point. Anything that is not rho is not worth doing.

### 4. Why the reported block 3 understates the benchmark

`R_hi = 0.3858` was derived on the *benchmark's* actives; we score on the *training*
actives, whose spread is 0.4345 — wider. At our rho the best attainable RMSE is 0.3784 on
our population against 0.3304 on the benchmark's, i.e. block 3 should be **0.46-0.64**
there against the 0.178 we report. The logged total is a floor.

### 5. The ceiling, computed

`R_lo = 0.1247` is the assay's own replicate error. An oracle that knows the true
biological mean exactly, scored through the official formulas over 200 noise draws:
**block1 2.97, block2 2.85, block3 2.99, total 8.81 / 9**. Maximum attainable Spearman is
`sqrt(R_hi^2 - R_lo^2)/R_hi = 0.946`. Ours is 0.540 — about 57 % of what the assay permits.
**9/9 is not reachable by anything.**

what changed: `_merge_objective` and an `objective` parameter on `_nested_merge` and
`fit_final`; `--template` on `predict`; `src/features_ext.py` and `src/features_struct2.py`
added and both measured as dead; weights refitted into `artifacts/bonus/`.
verdict: **ship base 2117 + `b1b2b3`.** Quote 3.84 cluster / 3.04 family, both.

---

## 2026-12-20 00:35 — circular folding works, and I duplicated it badly before noticing

A teammate had already shipped `src/circ_bpp_features.py` and `src/branch_circ_bpp.py`. I
wrote `src/features_circ.py` without checking the repository first and it was a strict
subset of theirs — circular thermodynamics and circular-minus-linear deltas, where theirs
adds the OpenVaccine positional statistics from the pair-probability matrix (`p_max`,
`p_2nd`, `p_gap`, `p_nb`, `p_ent`, `p_span`, aggregated globally and by 5'/core/3' region)
and a better structural delta, `circ_ss_hamming_diff`. Mine is deleted. **Grep before
writing a feature module; three people are committing to this repository tonight.**

Scored their OOF with our scorer. Their branch is base features **plus** the circular block,
under the same outer-fold early stopping as branch A's figures, so the comparison is like
for like:

| protocol | branch A | A + circular/bpp | gain |
|---|---:|---:|---:|
| `cluster` | 35.22 | **36.08** | **+0.86** |
| `family` | 18.78 | **18.94** | +0.16 |

Positive on both, mostly on `cluster`. The reasoning holds up: a circle has no free ends, so
the insert's 5' and 3' regions are adjacent and can pair, which is exactly where our
strongest linear features look. It is also the only thing in our pipeline that matches the
assay's own geometry, and no published IRES model does it — all of them assume linear mRNA.
That makes it a presentation point as well as a scoring one.

**Integration warning for S1.** Their OOF carries `NaN` in the 88 rows where `log2_hepa` is
missing, exactly matching the unmeasured rows. That is defensible, but `scoring.score`
rejects non-finite values outright, so a blend that reads these files will fail rather than
degrade. Either fill those rows before blending or teach the blend to mask them.

The tcell inversion reproduces here from a completely different feature set: rho among true
actives is **-0.282** under `family`, against **+0.307** under `cluster`. Two independent
feature sets now show the same sign flip, so it is a property of the data and the split, not
of any one representation.

what changed: `src/features_circ.py` deleted as redundant. No new measurement of mine.
verdict: **keep the circular block.** Earned on both protocols, cheap, and it answers the
judges' circular-context question directly.

---

## 2026-12-20 00:30 — M4, RNA-FM fine-tuned end to end, both protocols, ONE seed

```
cluster-CV:  B1 11.21  B2  4.10  B3  0.00  B4 13.32  total 28.63  (1 seed, PASS)
family-CV:   B1  5.73  B2  3.16  B3  0.00  B4  8.47  total 17.37  (1 seed, WARN)
```
`artifacts/oof_rnafm_v2_{cluster,family}.npy`, verified with `src/check_oof.py`. Full
account in [`07-m4-rnafm-finetune.md`](07-m4-rnafm-finetune.md), live state and Drive file
ids in [`../../work/ft/STATE.md`](../../work/ft/STATE.md).

what changed: `multimolecule/rnafm` fine-tuned on the A100 — top 4 of 12 layers unfrozen
(`lr 3e-5`, head `5e-4`, cosine + 10 % warmup, 12 epochs, batch 8), learnable ScalarMix over
all 13 hidden states, masked `[mean, max, attn, 5'-100, 3'-100]` pooling, per-cell
standardized SmoothL1 + active BCE + in-batch Pearson, checkpoint selection on val
`B1+B2+B4`. ~4.5 min a fold, ~45 min a seed. **Memory was never the constraint** — the
LoRA-vs-full fork was resolved to full fine-tuning and 40 GB was never close.

**Worse than branch A standalone on both protocols. Keep it anyway, for one reason:** it
retains **61 %** across the family split against branch A's 53 %, and its `family` block 2
is **3.16 against branch A's 2.83** — the only artefact here whose block 2 does not
collapse when homology is removed. Block 2 is the ρ-on-actives axis behind 33 of 75 points.

Blend into branch A's 5-seed mean, z-matched per column then mapped back onto A's own
location and scale — the formula and the sweep are in `work/ft/blend_check.py`, which
reproduces this table from `artifacts/`:

| protocol | base | w=0.10 | w=0.30 | **w=0.40** | w=0.50 |
|---|---:|---:|---:|---:|---:|
| cluster | 35.84 | 35.78 | 35.22 | 34.73 | 34.10 |
| family | 19.05 | 19.73 | 20.66 | **20.83** | 20.66 |

**family +1.78, cluster −0.06.** A family-protocol instrument only; an earlier claim from
this lane that the cluster blend was free (+0.01) was measured against a different base and
does not hold against branch A's 5-seed mean. Corrected here.

verdict: **keep for the family protocol, at one seed, with two caveats that must travel
with the number.** (1) **One seed** — rule 6 is not met; seeds 43/44 were never run because
the Colab execution channel stopped running cells at 23:13 (a bare `print("ping")` hung the
full 1800 s twice, `execution_count` null afterwards). (2) **The weights are not in the
repository** — ten 138 MB `model.pt` in Drive, too large for the connector, unreachable
without a live runtime; so the branch has an OOF result and **no path into `predict.py`**.
Measured against the honest alternative — branch A plus *frozen* RNA-FM embeddings, 19.64
family — fine-tuning is worth **+1.19**, on CPU-free hardware with an AGPL dependency.
`multimolecule` is AGPL-3.0 and that is still undecided.

Also superseded here: M4 v1 (`oof_rnafm_{cluster,family}.npy`, 19.80 / 1.87 **FAIL**, family
ρ negative on mtubes and tcell). **Do not ensemble v1.** The four fixes that bought +8.83
cluster / +15.50 family are listed in the note.

---

## 2026-12-20 00:20 — M-C reported: frozen RNA-FM says no on rho, yes on cross-family robustness

Lane S4 step 1 is done and I verified its three load-bearing claims against our own scorer
rather than taking the report on trust. All three hold:

```
family protocol, seed 42
  branch A          B1 5.43  B2 2.43  B4 10.23   sum 18.09
  A + both poolings B1 6.21  B2 2.56  B4 11.11   sum 19.88   +1.79
```

14 OOF files, every one `(1686, 3)`. Full table in
[`04-s4-frozen-rnafm-embeddings.md`](04-s4-frozen-rnafm-embeddings.md).

**The headline answer is no.** Frozen `multimolecule/rnafm` embeddings do not raise rho among
the true actives on any cell type under either protocol — which was the question the lane
existed to settle, and it matches the published pattern that frozen nucleotide-model
embeddings lose to k-mer baselines on small datasets. Block 2 actually *falls*, 2.74 to 2.43.

**But they are not worthless, and the shape of the gain is the interesting part.** Under
`family` the embeddings add +1.70 ± 0.10 over three paired seeds, and every point of it is
block 1 (+1.06) and block 4 (+0.96). Under `cluster` they cost −0.45. So the embeddings carry
something that survives a family boundary and that our k-mer features do not, while adding
nothing at all to the ranking of actives. That is cross-family robustness, not signal
strength, and the trade is S1's call at integration: `artifacts/oof_s4_A_both_family.npy`.

Two findings from the lane worth more than the verdict:

**1. Pool the middle, not the end.** `midlate` beat `last` consistently — 24.6 against 21.4
on cluster, 13.1 against 7.0 on family. Anyone returning to this model family should not use
the final layer.

**2. The tcell result is alarming and is not an embedding finding.** Branch A's own rho among
true actives for tcell is **-0.252** under the family protocol (verified; -0.25 to -0.34 in
every variant the lane ran). Off-family, our T-cell ranking of actives is *anti-correlated*
with the truth, and block 2 for tcell is being floored at zero by the scorer rather than
earned. Under `cluster` the same quantity is +0.324. A ranking that inverts across a family
boundary is the signature of family identity wearing a disguise — the same mechanism the
length investigation exposed, but sharper, because here it changes sign rather than merely
weakening. **This is the sharpest open problem we have.**

Nothing truncated: `max_position_embeddings` is 1026 against 1002 tokens for a 1000 nt
sequence, asserted per batch. No GPU, no CU: the forward pass over 1686 sequences took
22.5 min on 8 CPU cores.

Dependency pin, for whoever reproduces it: `multimolecule` 0.2.3 imports only under torch
2.8.0 and transformers 5.27.1 with `kernels` absent — newer torch drops `torch.jit.script`
and transformers < 5 lacks `transformers.initialization`, and both fail at import. Verified
afterwards that numpy, pandas, scipy, sklearn and lightgbm are unchanged.

Licence: AGPL-3.0, no weights committed, caches gitignored. **Moot while the answer is no** —
but if anyone takes the family gain, it has to be decided before the code ships.

what changed: M-B and M-E not started; the brief's order is hard and step 1 said no.
verdict: **do not pursue frozen embeddings for rho.** Hand the family OOF to S1 as an
optional robustness term. Spend remaining time on the tcell inversion, not on M-B.

---

## 2026-12-19 23:45 — M5, the bonus single-cell specialists, both protocols

Not the main model: the optional bonus, blocks 1-3 only, **3 points a block, 9 a cell**,
on one cell type the organisers name later. Three specialists, one pipeline, cell type a
parameter. `src/bonus.py`, weights in `artifacts/bonus/`, full write-up in
[`04-m5-bonus-specialists.md`](04-m5-bonus-specialists.md).

```
cluster-CV:  mtubes 2.05+/-0.06   tcell 3.60+/-0.07   hepa 3.65+/-0.06   (of 9, 5 seeds)
family-CV:   mtubes 0.29+/-0.16   tcell 0.00+/-0.00   hepa 2.96+/-0.07   (of 9, 5 seeds)
```
Against the shipped branch's own column, same folds, same seeds, identical calibration:
**+0.23 / +0.45 / +0.11** on cluster, **-0.16 / 0.00 / +0.08** on family.

what changed: three heads per cell (full-range regressor, activity classifier,
actives-only regressor), mixed as `(1-t)z(full) + t z(act) + l z(logit)` with `t`, `l`
and the calibration scale chosen **per cell** and **out of fold**. The shipped model must
hold those common across cell types or block 4 collapses; a specialist has no block 4.

Two findings that are not about the bonus:

**The family protocol does not measure mtubes or tcell.** 204 of 207 myotube actives and
297 of 300 tcell actives are Picornaviridae, i.e. family fold 0 entirely. Fold 0 trains on
**3** actives; folds 1-4 hold 0, 1, 2 and 0 actives to validate on, and blocks 2-3 see
actives only. The control: branch A's own column on the same folds scores 0.45 and 0.00.
Both collapse together. Quote those two as *unmeasurable*, not as model ability. Hepa,
whose actives spread across families, keeps 81% of its cluster score — that is what a real
family number looks like.

**Our training proxy understates block 3 for every branch.** Constant-kappa RMSE on
*training* actives is 0.661 / 0.768 / 0.435 against leaflet `R_hi` 0.491 / 0.698 / 0.386,
so block 3 pays nothing until rho among actives exceeds 0.67 / 0.44 / 0.45. The bonus lane
reaches 0.244 / 0.478 / 0.503 and so scores a measured block 3 for tcell (0.204/5) and hepa
(0.114/5) — the only non-zero measured block 3 anywhere in the repository.

verdict: **keep, and submit the bonus if the named cell type is tcell or hepa.** The gain
over the main model is real, consistently signed and small. A defect found by
`src/check_oof.py` and fixed: an unguarded calibration scale on a near-empty fold produced
RMSE 534.664 and a **-0.54** correlation with the truth on tcell/family. Guarded now;
cluster numbers byte-identical after the fix.

---

## 2026-12-19 22:48 — a third of the blend gain was selection optimism

`nu_shared` and `nu_cell` were chosen by sweeping them on the same out-of-fold matrix the
result was read off. Two free scalars and a noisy objective: some of the +0.62 could be the
sweep fitting fold noise. Measured it instead of assuming. `work/cv/nested_blend.py`.

Nested selection: for each outer cluster fold the pair is chosen on the other four folds
only and applied to the held-out rows, then the assembled full-length vector is scored once,
so no row is ever scored under a pair that saw it. Nothing is retrained — the branch OOF
matrices are fixed inputs and only the two scalars are re-selected.

```
branch A alone                   35.833   (blocks 1 + 2 + 4)
selected and scored on all rows  36.452   gain +0.620   <- what we published
nested selection                 36.219   gain +0.386   <- honest
                                          optimism +0.234
```

**The gain is real but 38% smaller than claimed.** Per-fold picks were (1.0, 0.4) three
times, (1.0, 0.5) once and (0.7, 0.3) once — stable enough that the optimism is modest
rather than ruinous, but they do disagree, which is the signature of a noisy objective.

Also checked the shipped weights, `nu = (1.5, 0.6)`, against the sweep optimum `(1.0, 0.4)`:
36.283 against 36.452 on our matrices. Within noise, and the comparison is approximate
anyway because `oof_variantG` was computed at `lambda = 0.3` while the shipped model uses
0.1, so its `g` is not exactly ours. **Not worth changing** — the honest reading is that any
pair in this neighbourhood performs the same and precision here is false.

Scope: cluster protocol only. The family-disjoint version needs branch G's OOF under that
protocol, which does not exist yet.

The block-3 scale is not implicated. It is derived from rho and R_hi rather than swept, so
it has nothing to leak.

what changed: nothing in the pipeline. A measurement of what an earlier number was worth.
verdict: **quote +0.386, not +0.62.** Corrected in `presentation/limitations.md`.

---

## 2026-12-19 22:10 — Windows checkout breaks the shipped weights; frozen RNA-FM settled as "no"

Two findings from standing up the inference environment on a **Windows** machine
(`uv venv --python 3.12`, the eight `environment.yml` pins installed exactly).

### 1. `core.autocrlf=true` corrupts every LightGBM booster — submission-breaking

`src/predict.py --self-test` failed with a wall of
`[LightGBM] [Fatal] Model format error, expect a tree here`. The committed boosters are
correct (`git diff` is empty); the **checkout** is not: with git's default
`core.autocrlf=true` on Windows every `artifacts/final/*.txt` arrives CRLF, and
LightGBM's text parser rejects it. The judges clone this repo themselves, so on any
Windows box the deliverable was dead on arrival and no one would have seen it from
macOS or Colab.

Fix: `.gitattributes` with `artifacts/final/*.txt -text` (plus `*.npy`/`*.npz binary`),
and the working copies normalised to LF. After that:

```
self-test: 12 synthetic rows predicted, repeat run identical: True
self-test PASSED
```

Inference now reproduces on Windows from a clean venv, weights straight out of the
repository, no retraining. **`.gitattributes` must be committed** — without it the fix
is local to this machine only.

### 2. Frozen RNA-FM embeddings: measured, and they do not help

Lane S4's matrices were on disk but had no number in this log. All recomputed by
`src/check_oof.py` (cluster protocol, the lane's own figures never read):

| matrix | total/75 |
|---|---:|
| `oof_cluster_seed42` (branch A control) | 35.52 |
| `oof_s4_A_pca64_cluster` (A + 64 PCs) | 35.54 |
| `oof_s4_A_midlate_cluster` (A + mid/late layers) | 35.17 |
| `oof_s4_A_last_cluster` (A + last layer) | 35.11 |
| `oof_s4_A_both_cluster` (A + both) | 35.07 |
| `oof_s4_midlate_cluster` (embeddings alone) | 24.63 |
| `oof_s4_last_cluster` (embeddings alone) | 21.37 |

**Disagreement #3 in `common/02-strategy-19dec-evening.md` is resolved by measurement,
and the resolution is "no".** Embeddings alone lose 11–14 points to 2117 hand-built
sequence features. Added to A they are flat at best: +0.02 for PCA-64 is inside the
±0.11 seed spread, every other variant is −0.35 to −0.45. The family matrices agree
(`oof_s4_A_family` 18.09, identical to the control; `oof_s4_last_family` **FAIL** 7.03).

This matches the NeurIPS 2026 result cited in the research — frozen nucleotide
embeddings losing to k-mers on 86–95 % of datasets — and it closes variant C.
**Do not spend the remaining hours on a representation branch.**

what changed: `.gitattributes` added, model files normalised to LF. No model change.
verdict: **inference verified on Windows; variant C closed.**

---

## 2026-12-19 22:05 — calibration scale raised from 0.05 to 0.20

Acted on the entry below. `artifacts/final/calibration.json`, one line, `s: 0.05 -> 0.2`.
Nothing else in the pipeline changed.

The scale is derived, not tuned, because the training proxy cannot measure block 3 — on
train, constant kappa already scores worse than `R_hi`, so every candidate scores 0.000
there and a sweep picks arbitrarily. That is how 0.05 was chosen in the first place.

`predict.py` applies `out = kappa_c + s * (y_c - centre_c)`, so `s` scales the amplitude
linearly and the target follows from the coupling identity: the amplitude that minimises
RMSE among actives is `rho * R_hi`, since the leaflet defines `R_hi` as the constant-kappa
error on the benchmark actives, i.e. the spread of the truth there. Measured out of fold,
`std(y | true active)` is 1.349 / 1.470 / 0.753, so the per-cell optima are s = 0.090 /
0.197 / 0.263. Per-cell scales are not available to us — they break block 4 — so the
question is which single shared `s` is best.

**Checked against both ends of the rho uncertainty**, since the benchmark's rho is unknown
and our two protocols disagree by a factor of two. Optimistic: the shipped model's own
cluster-CV rho, 0.248 / 0.414 / 0.512. Pessimistic: branch A under the family-disjoint
protocol, 0.012 / 0.000 / 0.393 — under that protocol the model has essentially no ranking
power among actives outside hepatocytes.

| shared s | block 3, optimistic rho | block 3, pessimistic rho |
|---:|---:|---:|
| 0.05 (as shipped) | 0.75 | 0.25 |
| 0.10 | 1.24 | 0.44 |
| **0.20 (chosen)** | **1.53** | **0.60** |
| 0.23 (optimistic optimum) | 1.56 | 0.58 |
| 0.30 | 1.41 | 0.45 |

0.20 is the maximin choice and **beats 0.05 under both regimes**, so this is not a bet on
which protocol the benchmark resembles. The curve is flat between 0.14 and 0.26, so the
exact value matters little; being at 0.05 mattered a lot.

Verified on the 200-sequence probe through the real inference path: blocks 1, 2 and 4 come
out identical to three decimals (20.472 / 17.065 / 20.781), block 3 moves 1.063 -> 5.339.
**Read that 5.339 as an upper bound, not a forecast** — those rows were in the training set,
so rho there is 0.98 and favours a far larger amplitude than the benchmark will. The honest
projection is the analytic one, +0.78 optimistic and +0.35 pessimistic. Output stays finite
and strictly positive, guid order is preserved, and `predict.py --self-test` passes with a
repeat run identical.

what changed: `artifacts/final/calibration.json`, `s` only. Lane S1's file; previous value
kept at `/private/tmp/.../calibration.json.bak` for this session only, and in git history.
verdict: **taken.**

---

## 2026-12-19 21:12 — the shipped model is over-compressed; a shared rescale is free

Not a new model. Ran the shipped `src/predict.py` end to end on 200 real training
sequences, stratified by length from 300 to 926 nt, to check the deliverable rather than
the branch.

**What is right.** The calibration is centred on kappa almost exactly — the offset of the
prediction mean over the true actives is -0.007 / -0.006 / +0.004. Ranking is intact,
`std(delta) > 0` on all three pairs, and a repeat run is byte-identical.

**What is left on the table.** Predictions among actives have std 0.061 / 0.069 / 0.032.
The amplitude that minimises block 3 is `rho * R_hi`, because the leaflet defines `R_hi`
as the constant-kappa error on the benchmark actives, which is the spread of the truth
there. At the rho we actually measure out of fold that target is 0.096 / 0.216 / 0.180,
so the shipped output is **1.6x to 5.7x too compressed**.

Per-cell multipliers would fix it exactly and cost more than they gain: measured earlier,
per-cell scales buy +1.28 on block 3 and lose -1.92 on block 4. A **single shared**
multiplier leaves blocks 1, 2 and 4 untouched — verified here, byte-identical at every m
tried, which is the separation theorem holding on real output:

| shared m | B1 | B2 | B3 (in-sample) | B4 |
|---:|---:|---:|---:|---:|
| 1.00 (shipped) | 20.472 | 17.065 | 1.063 | 20.781 |
| 4.25 | 20.472 | 17.065 | 5.808 | 20.781 |
| 5.00 | 20.472 | 17.065 | 7.195 | 20.781 |

**Read the in-sample block 3 as an upper bound, not a forecast.** These rows were in the
training set, so rho among actives is 0.98-0.99 here and the amplitude that suits that rho
is far larger than the one that suits the benchmark. Projected analytically at the
out-of-fold rho, with b = 0:

```
block 3:  0.53 / 15 as shipped  ->  1.05 / 15 at m = 4.25     gain +0.52
```

The optimum is flat between m = 3.5 and m = 5 (1.01 to 1.05), so the exact value does not
matter much; being at m = 1 does.

what changed: nothing in this entry; acted on in the entry above, where the gain is
re-derived out of fold and comes out larger (+0.78) than the +0.52 estimated here from the
in-sample probe.
verdict: **taken — see the entry above.** The direction holds under every rho we have measured: the shipped
output is too compressed, never too wide. If the benchmark's rho turns out higher than our
estimate, a larger m would be better still.

---

## 2026-12-19 20:34 — branch A under the genuinely family-disjoint protocol

```
family-CV:   B1  5.51  B2  2.74  B3  0.00  B4 10.36  total 18.61  (5 seeds, +/-0.46)
```

Compared with the entry below, which reported 19.07 under what the fold file now calls
`lofo`:

| protocol | families straddling folds | total | spread |
|---|---:|---:|---:|
| `cluster` | all of them | 35.42 | ±0.11 |
| `lofo` — Picornaviridae alone in fold 0, rest by cluster | 40 of 63 | 19.07 | ±0.42 |
| `family` — family-disjoint throughout | **0 of 63** | **18.61** | ±0.46 |

Fold 0 is identical in the two strict protocols — exactly the 706 Picornaviridae rows — so
the difference is entirely in folds 1 to 4, where `lofo` still lets homology through.
Removing that leak costs a further **-0.46**, the same size as the seed spread, so the
effect is at the edge of what five seeds resolve. It is consistently signed: four of the
five seeds are lower under `family`.

what changed: nothing in the model. Fold construction only.
verdict: **quote 18.61 as the floor.** `lofo` stays in the fold file because AGENTS.md
rule 4 asks for Picornaviridae as its own fold by name, but `family` is the stricter test
and the one to report against.

---

## 2026-12-19 20:28 — the shipped model on both protocols, and the nested check

The shipped model (`src/fit_final.py`), rerun with the CV pass executed **twice**, on the
`cluster` folds and on the `family` folds of `artifacts/folds.npz`. Constants fitted on the
cluster out-of-fold matrix only; the family protocol is measured and never tuned against.

**Measured — every block scored, nothing projected. This is the quotable pair.**

```
cluster-CV:  B1 13.41  B2  7.05  B3  0.00  B4 16.34  total 36.80  (1 seed, 42)
family-CV:   B1  4.48  B2  2.86  B3  0.00  B4  9.30  total 16.65  (1 seed, 42)
```

**With block 3 projected analytically at `s = 0.20` — NOT a measurement.**

```
cluster-CV:  B1 13.41  B2  7.05  B3  1.50*  B4 16.34  total 38.30  (1 seed, 42)
family-CV:   B1  4.48  B2  2.86  B3  0.56*  B4  9.30  total 17.20  (1 seed, 42)
```
`*` analytic from rho, per protocol; ceilings 1.80 and 0.64.

**Measured block 3 is 0.00, and it is 0.00 for every full branch we have.** The leaflet
defines `R_hi` on the *benchmark* actives; the training actives are more dispersed than
that by construction, so the scored number clips to zero at every amplitude. It cannot
rank branches — and it must still be the number we quote, because this is precisely where
the log has already lied to us once: the logged 38.13 does not reproduce (`check_oof.py`
makes `oof_best.npy` 36.45), and the missing 1.68 **is** an analytically projected block 3
written down as if it had been measured. `src/fit_final.py` now prints both, labelled, and
`calibration.proposed.json` carries `block3_measured` and `block3_projected_*` as separate
keys with a note between them. Two different kinds of number may not look alike.

**Generalisation gap 20.2 points measured** (21.1 with block 3 projected) — larger than
branch A's 16.35, because the blend's extra terms are themselves cluster-fitted.
rho on actives:

| | mtubes | tcell | hepa |
|---|---:|---:|---:|
| cluster | +0.248 | +0.414 | +0.512 |
| family | +0.076 | **−0.259** | +0.401 |

**T cells go negative under the family split.** Not merely weak — anticorrelated. Holding
out Picornaviridae leaves 3 active T-cell sequences in training, so this is the protocol
asking for a phenotype the model has three examples of, and the model answering with the
wrong sign. Hepatocytes, which have Flaviviridae on both sides of the split, hold up
(0.512 → 0.401). **Only the hepatocyte axis survives a family split at all.**

### The nested check: the constants are *not* overfitted

Each cluster fold scored with `lambda`, `nu_shared`, `nu_cell` chosen on the other four
folds only, against the same fold scored with the constants chosen on all five. Paired,
same folds, same model — the only difference is where the constants came from. The
centring of `g` is refitted per fold too, so the held-out fold leaks nothing.

```
constants refitted per fold :  38.62 +/- 1.72
constants from all folds    :  38.71 +/- 1.70
optimism                    :  +0.09 +/- 0.14
```

Per-fold picks: `(0.1, 1.5, 0.6)` three times, `(0.05, 1.5, 0.6)` twice. Both `nu` are
identical in all five folds; only `lambda` moves, between two adjacent grid points.

verdict: **the tuning hole we flagged is not a real hole — close it.** The optimism is
+0.09 points on a 38-point number, well inside the ±1.7 fold-to-fold spread. The limitation
in `presentation/limitations.md` that said "a nested protocol is needed before the number
is quotable" has now been run, and it clears the number. What makes 38.30 optimistic is the
**protocol**, not the tuning: 21 points against 0.09, a factor of 230.

### The calibration scale `s`: the old sweep had no signal, confirmed

Confirming Heorhii's derivation (`origin/main 032fdd4`) with an independent measurement on
this out-of-fold matrix. Block 3 for the calibrated prediction, scored three ways:

| s | via `rmse_at(rho)` | empirical, train actives | amplitude-aware |
|---:|---:|---:|---:|
| 0.002 | 1.800 | 0.000 | 0.029 |
| 0.05 (shipped) | 1.800 | 0.000 | 0.650 |
| 0.20 | 1.800 | 0.000 | 1.497 |
| 0.25 | 1.800 | 0.068 | 1.549 |
| 1.00 | 1.800 | 0.000 | 0.000 |

**Both of the paths the original sweep could have taken are degenerate.** `rmse_at(rho)`
returns the identical 1.800 at every `s`, because Spearman is invariant under a positive
rescale — it reports the *ceiling*, not what the shipped amplitude delivers. The empirical
train proxy is 0.000 almost everywhere, because the constant-kappa RMSE on train already
exceeds the leaflet `R_hi`. **The shipped 0.05 was an arbitrary pick out of a flat sweep,
and so is anything a wider grid returns.** Do not read the earlier note about "the optimum
sitting on the edge of the grid" as a result; there was no optimum to sit anywhere.

The third column is the same analytic decomposition Heorhii used, made a function of the
amplitude instead of assuming it optimal:
`RMSE(s)^2 = sd_hat^2 + R_hi^2 − 2·rho·sd_hat·R_hi`, bottoming out at `sd_hat = rho·R_hi`.
It is a derivation discretised for printing, **not a search**, and `src/fit_final.py` no
longer picks `s` from any grid: `S_SHARED = 0.20` is a constant with the derivation in the
comment, and `S_GRID` is kept and labelled as diagnostics.

Per-cell optima it implies, with the per-cell `std(y | truly active)` measured here:

| | rho | std(y\|act) | rho·R_hi | implied s_c |
|---|---:|---:|---:|---:|
| cluster mtubes | +0.248 | 1.137 | 0.122 | 0.107 |
| cluster tcell | +0.414 | 1.245 | 0.289 | 0.232 |
| cluster hepa | +0.512 | 0.646 | 0.198 | 0.306 |
| family mtubes | +0.076 | 0.826 | 0.037 | 0.045 |
| family tcell | −0.259 | 0.612 | 0.000 | 0.000 |
| family hepa | +0.401 | 0.526 | 0.155 | 0.294 |

Per-cell scales are not available to us — measured earlier, they buy +1.28 on block 3 and
lose −1.92 on block 4 — so one shared value it is. **0.20 against 0.25 is worth 0.05 of a
point**, on either protocol:

| s | cluster total | family total |
|---:|---:|---:|
| 0.14 | 38.17 | 17.09 |
| **0.20** | **38.30** | **17.20** |
| 0.25 | 38.35 | 17.25 |
| 0.26 | 38.36 | 17.26 |

(Totals in this table carry the projected block 3. Measured, every row is 36.80 and 16.65 —
`s` cannot move a number that is clipped to zero.)

The cluster rho would prefer ~0.26 and the family rho would prefer ~0.05; 0.20 is the
compromise that does not bet on which the benchmark resembles, and the whole range is worth
less than a quarter point. **Take 0.20 and stop thinking about it.**

what changed: `main()` in `src/fit_final.py` now runs the CV pass on both protocols,
reports both, and runs the nested check; `s` became analytic. Weights refitted on the
shared folds — 9 boosters, 9.4 MB, `artifacts/final/`. `predict.py --self-test` passes,
two runs byte-identical. The metadata went to `artifacts/final/calibration.proposed.json`;
`calibration.json` is merged by hand, because more than one lane writes it. Block 3 is now
printed twice, labelled MEASURED and PROJECTED, everywhere it appears.
verdict: **keep.** Quote **36.80 / 16.65 measured**, or 38.30 / 17.20 if the projected
block 3 is spelled out as projected. Always both protocols, never one.

---

## 2026-12-19 19:41 — branch A under both protocols, five seeds — THE NUMBER OF RECORD

```
cluster-CV:  B1 13.32  B2  5.76  B3  0.00  B4 16.35  total 35.42  (5 seeds, +/-0.11)
lofo-CV:     B1  5.62  B2  2.84  B3  0.00  B4 10.61  total 19.07  (5 seeds, +/-0.42)
```
This row was reported as `family-CV` when it was measured; it is the `lofo` protocol. The
family-disjoint number is 18.61, in the entry above.

**Generalisation gap: -16.35 points.** The cluster protocol flatters branch A by 46%.

Share of the cluster score the family protocol retains, per block:

| | B1 | B2 | B4 | total |
|---|---:|---:|---:|---:|
| cluster | 13.32 | 5.76 | 16.35 | 35.42 |
| family | 5.62 | 2.84 | 10.61 | 19.07 |
| retained | **42%** | 49% | **65%** | 54% |

**Block 4 is the most transferable thing we have, block 1 the least.** That is the opposite
of what the cluster numbers suggest, where block 1 looks solid. The reading: deciding
*whether* an element is active is mostly family recognition and does not survive a family
split; deciding *which cell type* prefers it rests partly on Flaviviridae, which stay in
training when Picornaviridae is held out, so the specificity axis keeps more of its signal.
rho among actives halves, 0.32 -> 0.16.

what changed: nothing in the model. Same branch A, same features, same hyperparameters —
only the split and the seed count.
verdict: **the cluster number is not reportable on its own.** Quote both, or quote family.

**A correction to why rule 6 asks for seeds.** The rule's stated reason is that a
single-seed number on 1686 examples is not evidence because seed variance is large. For
this model it is not: +/-0.11 on cluster and +/-0.42 on family, against a 16.35-point
protocol gap. Seeds are cheap and worth keeping, but **the protocol is where the variance
lives**, by two orders of magnitude. Anyone choosing between models on cluster-CV alone is
reading noise about generalisation, not seed noise.

---

## 2026-12-19 — branch A + branch G blend, shared-scale calibrated

```
cluster-CV:  B1 13.52  B2  6.79  B3  1.68*  B4 16.14  total 38.13  (1 seed)
family-CV:   pending
```
`*` projected analytically — the training proxy reads block 3 as 0.000 at every scale,
because its constant-kappa RMSE already exceeds the leaflet `R_hi`.

what changed: added `nu_shared * shared + nu_cell * (g_c - shared)` on top of branch A,
with `nu_shared = 1.0`, `nu_cell = 0.4`; one shared calibration scale.
cluster bootstrap, 400 resamples, blocks 1+2+4: gain **+0.62**, 95% CI [+0.20, +1.05],
positive in 100% of resamples.
verdict: **keep**, but both `nu` and the scale were tuned on the same out-of-fold matrix
they are scored on, so the gain is optimistically biased. Needs a nested protocol.

## 2026-12-19 — branch G alone, two-stage, as a replacement for A

```
cluster-CV:  B1 12.81  B2  7.49  B3  0.00  B4 10.21  total 30.50  (1 seed, best lambda = 0.3)
family-CV:   not run
```
what changed: stage 1 binary activity classifier, stage 2 regressor trained **only on
actives**, merged as `y_act_c + lambda * logit(P_c)`.
verdict: **reject as a replacement, keep as an additive term.** The hypothesis held — rho
among actives rose 0.324 -> 0.439 mean, 0.519 for tcell — but block 4 collapsed to 0.28 at
lambda = 0, because block 4's strength comes from the full-range prediction: the
hepa-vs-rest axis is largely about whether an element is active at all, 56% against 12%.
An actives-only regressor discards that by construction.

## 2026-12-19 — branch A, 2117 sequence features + LightGBM per cell type

```
cluster-CV:  B1 13.59  B2  5.83  B3  0.00  B4 16.42  total 35.83  (1 seed)
family-CV:   superseded — see the 19:41 entry, which re-runs this branch properly
```
The 35.83 here and the 35.42 above are the same branch; the difference is that
`evaluate.py` also seeds bagging and feature sampling, while `baseline.py` set only
`seed`. 35.42 +/- 0.11 is the number to quote.
what changed: the first real branch. k-mers k=1..5 global and k=1..4 on 120-nt head/tail
windows, 59 ITAF motif and composition counts, 14 ViennaRNA structure features.
per cell: AP 0.549 / 0.790 / 0.873; rho on actives 0.196 / 0.309 / 0.467.
delta Spearman: mtubes-tcell +0.601, mtubes-hepa +0.859, tcell-hepa +0.885.
verdict: **keep** as the base. Beats the team's k-mer ridge baseline (20.9) by 14.9.

## 2026-12-19 — ablation: branch A without `length` and `log_length`

```
cluster-CV:  B1 12.66  B2  5.59  B3  0.00  B4 15.42  total 33.66  (1 seed)
family-CV:   pending
```
what changed: dropped the two length features, 2117 -> 2115.
verdict: **keep the fallback.** Costs only -2.17, and the no-length model clearly beats a
length-only control inside narrow length strata (0.53-0.82 against 0.11-0.42 for mtubes),
so content is not merely re-reading length. Saved as `artifacts/oof_nolength.npy` in case
the benchmark's length distribution differs from training.

## 2026-12-19 — control: `length` as the only feature

```
cluster-CV:  B1 11.30  B2  5.97  B3  0.00  B4 12.48  total 29.75  (1 seed)
family-CV:   not run
```
what changed: one feature, nothing else.
verdict: **a control, not a candidate — and a warning.** 83% of branch A's block 1, 76% of
its block 4, and a *higher* block 2. Length proxies virus family: the dependence is a band
peaking at 700-800 nt, and enteroviral 5'UTRs have a median length of 741-745 nt. Full
analysis in [`03-heorhii-scoring-and-experiments.md`](03-heorhii-scoring-and-experiments.md)
section 4.

## 2026-12-19 — scorer replica self-test

Not a model. `src/scoring.py` reconstructed from the leaflet; kappa recomputed from the
training actives matches the published 0.8518 / 1.0658 / 0.6422 exactly, which is what
makes the replica trustworthy as a compass.

Reference points: perfect 75.000, constant kappa 0.000, random 0.477, truth plus
sigma = 0.5 noise 53.054, **cell-type blind 22.218 with block 4 at exactly 0**.
verdict: use as the optimisation target. Check `std(delta) > 0` before every submission.

---

---

## Appendix — raw run tables, hepa bonus, 2026-12-20

`work/` is gitignored, so these tables are copied here before those logs are cleaned up.
Columns: block1 block2 block3 total total_proj average_precision spearman_active rmse_active.
`ensemble` scores the seed-averaged prediction, which is what ships; `seed_mean` is the mean
over the individual seeds and runs ~0.07 lower. Every number here can be recomputed exactly
from the tracked matrices `artifacts/oof_bonus2_hepa_*.npy` without refitting anything --
that is the durable record, these tables are the convenience copy.

**run2: feature groups x objective, 12 configurations** (`work/m5b/run2.log`, not tracked by git)

```
   mode protocol objective      kind  block1  block2  block3  total  total_proj  average_precision  spearman_active  rmse_active
   base  cluster      b1b2  ensemble   2.113   1.550   0.079  3.742       4.300              0.870            0.517        0.379
   base  cluster      b1b2 seed_mean   2.093   1.522   0.056  3.671       4.229              0.867            0.507        0.381
   base  cluster    b1b2b3  ensemble   2.038   1.620   0.178  3.836       4.360              0.859            0.540        0.370
   base  cluster    b1b2b3 seed_mean   2.022   1.600   0.159  3.781       4.305              0.857            0.533        0.372
   base   family      b1b2  ensemble   1.697   1.306   0.000  3.003       3.445              0.809            0.435        0.412
   base   family      b1b2 seed_mean   1.658   1.288   0.000  2.946       3.375              0.803            0.429        0.415
   base   family    b1b2b3  ensemble   1.681   1.355   0.000  3.036       3.514              0.807            0.452        0.409
   base   family    b1b2b3 seed_mean   1.634   1.319   0.000  2.953       3.405              0.800            0.440        0.412
struct2  cluster      b1b2  ensemble   2.139   1.530   0.048  3.718       4.290              0.874            0.510        0.382
struct2  cluster      b1b2 seed_mean   2.115   1.507   0.027  3.649       4.222              0.870            0.502        0.383
struct2  cluster    b1b2b3  ensemble   2.039   1.614   0.157  3.811       4.350              0.859            0.538        0.372
struct2  cluster    b1b2b3 seed_mean   2.016   1.585   0.133  3.734       4.270              0.856            0.528        0.374
struct2   family      b1b2  ensemble   1.689   1.318   0.000  3.007       3.458              0.808            0.439        0.410
struct2   family      b1b2 seed_mean   1.671   1.295   0.000  2.966       3.401              0.805            0.432        0.412
struct2   family    b1b2b3  ensemble   1.622   1.376   0.000  2.998       3.491              0.798            0.459        0.406
struct2   family    b1b2b3 seed_mean   1.600   1.347   0.000  2.947       3.420              0.795            0.449        0.408
    all  cluster      b1b2  ensemble   2.136   1.530   0.054  3.719       4.285              0.873            0.510        0.381
    all  cluster      b1b2 seed_mean   2.113   1.510   0.027  3.650       4.226              0.870            0.503        0.383
    all  cluster    b1b2b3  ensemble   2.037   1.618   0.182  3.838       4.356              0.859            0.539        0.370
    all  cluster    b1b2b3 seed_mean   2.013   1.598   0.151  3.762       4.292              0.855            0.533        0.373
    all   family      b1b2  ensemble   1.701   1.344   0.000  3.045       3.514              0.810            0.448        0.410
    all   family      b1b2 seed_mean   1.663   1.330   0.000  2.993       3.452              0.804            0.443        0.412
    all   family    b1b2b3  ensemble   1.676   1.339   0.000  3.016       3.482              0.806            0.446        0.412
    all   family    b1b2b3 seed_mean   1.646   1.312   0.000  2.958       3.405              0.801            0.437        0.415
```

**run3: rank target on the actives head** (`work/m5b/run3_rank.log`, not tracked by git)

```
     mode protocol objective      kind  block1  block2  block3  total  total_proj  average_precision  spearman_active  rmse_active
base_rank  cluster      b1b2  ensemble   2.109   1.594   0.122  3.826       4.382              0.869            0.531        0.375
base_rank  cluster      b1b2 seed_mean   2.086   1.567   0.100  3.752       4.306              0.866            0.522        0.377
base_rank  cluster    b1b2b3  ensemble   2.028   1.650   0.202  3.880       4.409              0.857            0.550        0.368
base_rank  cluster    b1b2b3 seed_mean   2.002   1.628   0.176  3.807       4.341              0.854            0.543        0.370
base_rank   family      b1b2  ensemble   1.670   1.389   0.000  3.059       3.563              0.805            0.463        0.405
base_rank   family      b1b2 seed_mean   1.631   1.366   0.000  2.997       3.484              0.799            0.455        0.407
base_rank   family    b1b2b3  ensemble   1.649   1.397   0.000  3.046       3.556              0.802            0.466        0.405
base_rank   family    b1b2b3 seed_mean   1.609   1.373   0.000  2.982       3.475              0.796            0.458        0.407
```
