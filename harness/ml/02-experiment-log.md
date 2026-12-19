# Experiment log

Newest first. Format and the two-numbers rule: see [`README.md`](README.md).

**Status note, 19.12.** Everything below was measured under `cluster-CV` at a single
seed, before `src/config.py` and `src/evaluate.py` existed. By rule 6 these are not yet
evidence. The two-protocol, five-seed re-run of branch A is in flight; its results replace
the `family-CV: pending` lines. Reproduce with `.venv/bin/python src/evaluate.py`.

Expect the family numbers to be much worse, and read them as a floor rather than as the
truth: holding out Picornaviridae leaves **3** active sequences for myotubes and **3** for
T cells on the training side, so for two of the three cell types the protocol asks for a
phenotype the model has three examples of.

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
family-CV:   pending
```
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
