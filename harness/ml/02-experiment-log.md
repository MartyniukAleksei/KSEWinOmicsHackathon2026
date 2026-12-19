# Experiment log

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

## 2026-12-19 20:28 — the shipped model on both protocols, and the nested check

The shipped model (`src/fit_final.py`), rerun with the CV pass executed **twice**, on the
`cluster` folds and on the `family` folds of `artifacts/folds.npz`. Constants fitted on the
cluster out-of-fold matrix only; the family protocol is measured and never tuned against.

```
cluster-CV:  B1 13.41  B2  7.05  B3  1.50*  B4 16.34  total 38.30  (1 seed, 42)
family-CV:   B1  4.48  B2  2.86  B3  0.56*  B4  9.30  total 17.20  (1 seed, 42)
```
`*` projected analytically at `s = 0.20`; see the calibration section below. At the
amplitude that would be optimal for the measured rho the ceiling is 1.80 and 0.64.

**Generalisation gap 21.1 points** — larger than branch A's 16.35, because the blend's
extra terms are themselves cluster-fitted. rho on actives:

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

The cluster rho would prefer ~0.26 and the family rho would prefer ~0.05; 0.20 is the
compromise that does not bet on which the benchmark resembles, and the whole range is worth
less than a quarter point. **Take 0.20 and stop thinking about it.**

what changed: `main()` in `src/fit_final.py` now runs the CV pass on both protocols,
reports both, and runs the nested check; `s` became analytic. Weights refitted on the
shared folds — 9 boosters, 9.4 MB, `artifacts/final/`. `predict.py --self-test` passes,
two runs byte-identical. The metadata went to `artifacts/final/calibration.proposed.json`;
`calibration.json` is merged by hand, because more than one lane writes it.
verdict: **keep.** Quote 38.30 / 17.20, and quote both.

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
