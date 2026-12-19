# M5 bonus specialists — 19/20 Dec 2026

Lane M5, the optional bonus: a single-cell-type specialist, up to 9 points — blocks 1, 2
and 3 only, **3 points each**, on ONE cell type the organisers name later. Because the
type is named later there are three specialists, one pipeline, cell type as a parameter.

Code: `src/bonus.py`. Weights: `artifacts/bonus/`. OOF: `artifacts/oof_bonus_<cell>_<protocol>.npy`
with a `.guid.npy` sidecar beside each.

**Revised 23:35 after an independent `src/check_oof.py` audit found a numerical defect in
the first family run. The scores did not change; the files did. Details in section 4.**

---

## 1. The model, and why it is not a copy of the main branch

Three sequence-only LightGBM heads per cell, the same three the shipped model composes:

| head | trained on | carries |
|---|---|---|
| `full` | every measured row, log2 regression | block 1 |
| `clf` | every measured row, `log2 > 0` | block 1 |
| `act` | **only the actives** of that cell, log2 regression | blocks 2 and 3 |

Merged as `(1−t)·z(full) + t·z(act) + l·z(logit P)` on standardised components, then
calibrated to `kappa_c + s_c·(· − centre)`.

The specialist's whole advantage is that **`t`, `l` and `s` are chosen per cell**. The
shipped model must hold them common across cell types or block 4 collapses — per-cell
scales were measured at +1.28 on block 3 against −1.92 on block 4. A specialist is scored
on one column and has no block 4 to protect, so the compromise simply is not there.
Capacity also follows the active count rather than the cell's name (207 / 300 / 895), so a
fourth cell type classifies itself.

`t`, `l`, `s`, the centring and rho are all fitted **on the folds other than the one being
scored** (`_nested_merge`), so none of the numbers below is tuned on the rows it is
measured on.

## 2. Results — measured, both protocols, 5 seeds (42–46)

Bonus frame: 3 points a block, 9 a cell. `main` is the shipped branch's column for the
same cell, same protocol, same seeds, same folds, put through the **identical** calibration
so block 3 is comparable rather than zero by construction.

| protocol | cell | B1 | B2 | B3 | total /9 | rho on actives | main /9 | delta |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| cluster | mtubes | 1.32 ± 0.02 | 0.73 ± 0.06 | 0.00 | **2.05 ± 0.06** | +0.244 ± 0.020 | 1.82 ± 0.08 | **+0.23** |
| cluster | tcell | 2.06 ± 0.03 | 1.43 ± 0.03 | 0.10 ± 0.02 | **3.60 ± 0.07** | +0.478 ± 0.010 | 3.15 ± 0.03 | **+0.45** |
| cluster | hepa | 2.10 ± 0.03 | 1.51 ± 0.03 | 0.04 ± 0.03 | **3.65 ± 0.06** | +0.503 ± 0.011 | 3.54 ± 0.02 | **+0.11** |
| family | mtubes | 0.21 ± 0.11 | 0.08 ± 0.05 | 0.00 | **0.29 ± 0.16** | +0.028 ± 0.016 | 0.45 ± 0.02 | **−0.16** |
| family | tcell | 0.00 | 0.00 | 0.00 | **0.00** | 0.000 | 0.00 | 0.00 |
| family | hepa | 1.64 ± 0.05 | 1.32 ± 0.05 | 0.00 | **2.96 ± 0.07** | +0.439 ± 0.017 | 2.89 ± 0.05 | **+0.08** |

Every figure is **measured**. The analytic block-3 projection is printed by `src/bonus.py cv`
in a separate section and is deliberately kept out of every total here; mixing the two is
what made the main branch's logged 38.13 read 1.68 points high.

The 5-seed ensemble, which is what ships, scores slightly above the per-seed mean:
2.10 / 3.68 / 3.72 on cluster, 0.25 / 0.00 / 3.03 on family.

**Verdict: the specialist beats the main model on its own column on the cluster protocol
for all three cell types, by +0.11 to +0.45 of 9.** The mechanism is the one predicted.
The gain is real but small: it is a few per cent of the bonus, not a different league.

## 3. The family protocol does not measure mtubes or tcell at all

This is the finding worth carrying to the slide, and it is arithmetic, not a model failure.
Actives per fold under the two protocols:

| protocol | cell | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|---|
| cluster | mtubes | 163 tr / 44 va | 157 / 50 | 175 / 32 | 160 / 47 | 173 / 34 |
| **family** | **mtubes** | **3 tr / 204 va** | 206 / **1** | 207 / **0** | 205 / **2** | 207 / **0** |
| **family** | **tcell** | **3 tr / 297 va** | 299 / **1** | 300 / **0** | 298 / **2** | 300 / **0** |
| family | hepa | 641 / 254 | 751 / 144 | 733 / 162 | 732 / 163 | 723 / 172 |

204 of 207 myotube actives and 297 of 300 T-cell actives are Picornaviridae, which is fold
0. So under the family split the model is asked to recognise the phenotype in 204 rows
having seen **three** examples, and the other four folds contain 0–2 actives between them,
which is nothing to score. Block 2 and block 3 are computed on actives only, so for these
two cell types the family protocol has essentially **no test set**.

The control settles that this is the protocol and not the model: the **main branch's own
column, on the same folds with the same calibration, scores 0.45 and 0.00**. Both models
collapse together. Hepatocytes, whose actives are spread across families, keep 81% of
their cluster score (2.96 against 3.65) — that is what a real family-generalisation number
looks like.

Read `family` for mtubes and tcell as *unmeasurable*, not as *zero ability*. Do not quote
"0.00" as a model result without the sentence above it.

## 4. The defect `check_oof.py` caught, and the fix

The first family run produced active-set RMSEs of **534.7** (tcell seed 42) and **58.1**
(seed 43), and the tcell/family matrix correlated with the truth at **−0.54** — a confident
wrong answer, the worst kind of artifact.

Cause: the calibration scale is `rho·R_hi / sd(prediction over the other folds' actives)`.
For fold 0 under `family`, the other folds hold three tcell actives; `sd` over three points
is near zero, the scale explodes, and 706 rows come out at ±500 log2 with a sign picked by
noise. Two guards now sit in `_nested_merge`:

- fewer than `MIN_ACTIVES_FOR_SCALE = 20` actives outside the fold → the fold is written at
  the constant kappa, which scores 0 honestly instead of scoring noise loudly;
- the calibrated spread of any fold is capped at `MAX_SPREAD = 2 · R_hi`.

After the fix: tcell/family RMSE 0.768 (constant kappa) and correlation 0.000, mtubes/family
unchanged at 0.086, **and every cluster number is byte-identical** — the guards are inert
wherever there is data, which is the point. All six matrices now carry a `.guid.npy`
sidecar, so `check_oof.py` proves the row order instead of inferring it, and all six pass
shape, dtype, scale, orientation, fold coverage and row order.

`check_oof.py` still reports WARN on each, for one reason: a single-column matrix has no
/75 total. Its "points carried" figures (4.65 / 8.01 / 8.13 cluster) are on the main
scoring's 18-point per-cell frame, not the bonus's 9.

## 5. Hepatocytes are the only place block 3 is measurable at all

`oof_bonus_hepa_cluster.npy` is the only artifact in the repository with a non-zero
measured block 3. The reason is not a trick; it is where the thresholds sit:

| cell | actives | constant-kappa RMSE on **training** actives | leaflet `R_hi` | headroom |
|---|---:|---:|---:|---:|
| mtubes | 207 | 0.6614 | 0.4911 | **−0.170** |
| tcell | 300 | 0.7677 | 0.6976 | **−0.070** |
| hepa | 895 | 0.4345 | 0.3858 | **−0.049** |

`R_hi` was computed on the benchmark actives, which are tighter than the training actives.
On the training proxy a model must therefore beat the constant predictor by 26% (mtubes),
9% (tcell) or 11% (hepa) before block 3 pays anything. In rho terms it needs
rho ≥ 0.67 / 0.44 / 0.45. We reach 0.244 / 0.478 / 0.503 — which clears the bar for tcell
and hepa and misses it for mtubes, exactly as the table shows.

So the hepa result is not a hepatocyte-specific insight so much as evidence that **the
training proxy understates block 3 for every branch**, and that at rho ≈ 0.5 the block
starts paying. The main branch should take this: its hepa rho is 0.47 and its block 3 is
0.00 only because its calibration scale is shared across three cell types and so is wrong
for all three. A per-cell scale is unavailable to it, but the arithmetic above says where
the money is.

## 6. What did not work

- **Two stages only (classifier + actives-only regressor), without the full-range
  regressor.** The first version of this lane, and it *lost*: mtubes/cluster/seed 42 scored
  1.41 against the main model's 1.86. The actives-only head lifts rho a little and throws
  away block 1, which is a third of the bonus. Adding `full` as a third component took the
  same cell to 2.09. Keep all three.
- **Picking the mix on the full out-of-fold matrix.** Inflates every number; the nested
  per-fold choice is what is reported.
- **Letting the analytic block-3 projection into a total.** Caught in review, removed.

## 7. How to reproduce

```
.venv/bin/python src/bonus.py cv       # both protocols, 5 seeds, ~27 min, vs the main model
.venv/bin/python src/bonus.py fit      # weights -> artifacts/bonus/
.venv/bin/python src/bonus.py self-test
.venv/bin/python src/bonus.py predict --cell hepa benchmark.csv bonus_hepa.csv
.venv/bin/python src/bonus.py predict --cell all  benchmark.csv bonus_all.csv
```

Component out-of-fold matrices are cached under `work/m5/components/`, so re-scoring after
a change to the merge or the calibration costs seconds rather than 27 minutes.
