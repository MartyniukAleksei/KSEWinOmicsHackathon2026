# Final ensemble verification — 20.12.2026

The fixed, equal-weight `LightGBM A+G + rank + delta` composition in
`artifacts/branches.json` was rechecked on the shared `artifacts/folds.npz` folds.
Protocols: `cluster` (GroupKFold by cluster) and `family` (family-disjoint, with
Picornaviridae alone in fold 0). Seeds: **42–46**. These are OOF scores from
`src/scoring.py`; block 3 is zero on this training-set proxy. Numbers are
mean ± population standard deviation across the five seeds.

| Model | Cluster / 75 | Family / 75 |
|---|---:|---:|
| Honest branch A (inner early stopping) | 34.36 ± 0.18 | 16.87 ± 1.29 |
| Branch A + rank + delta, equal weights | 36.14 ± 0.09 | 27.13 ± 0.83 |
| A+G LightGBM composition, fixed-round OOF | 36.53 ± 0.05 | 17.30 ± 0.30 |
| **A+G + rank + delta, equal weights** | **36.56 ± 0.05** | **27.26 ± 0.23** |

Paired improvement of the proposed composition over A+G: **+0.03 ± 0.08**
cluster, **+9.96 ± 0.20** family. Individual family scores for the proposed
composition at seeds 42–46: **26.88, 27.23, 27.54, 27.22, 27.44**. Blocks
(mean): cluster **B1 12.95, B2 7.33, B3 0, B4 16.28**; family **B1 9.45,
B2 4.94, B3 0, B4 12.87**. Active Spearman in the family OOF:
`mtubes 0.265 ± 0.013`, `tcell 0.125 ± 0.030`, `hepa 0.448 ± 0.008`.

## What was run

- Branch A's five existing OOF files were produced by `src/evaluate.py` with
  inner early stopping, so the evaluated outer fold did not choose its own
  iteration.
- A+G was refitted in `work/ensemble_verify/m0_oof.py` on both protocols and all
  five seeds with fixed rounds (`reg_full 500`, `clf 180`, `reg_act 320`). It uses
  the shipped `lambda=0.1`, `nu_shared=1.5`, `nu_cell=0.6` without tuning on the
  evaluated folds. This tests the shipped composition but is **not an exact
  OOF reconstruction of the final all-data boosters**, whose round counts differ.
- Rank and delta were refitted from `src/branch_rank.py` at seeds 43–46; seed 42
  uses the committed OOF matrices. Each branch was z-scored per cell column and
  averaged with equal weight, exactly as `src/predict.py` does. Inputs were the
  same sequence-derived features; taxonomy and cluster were used only for CV.
- `work/ensemble_verify/score.py` reproduces the table and writes per-seed
  blocks to `work/ensemble_verify/scores.json` (local experiment outputs).
- `src/predict.py --list-branches` shows all three branches READY;
  `src/predict.py --self-test` passed on 12 new synthetic sequences, with finite
  positive ratios and a byte-identical repeat run.
- All three branch specs are now `required: true` in `artifacts/branches.json`:
  an absent rank or delta weight fails loudly instead of silently changing the
  blend while retaining the three-branch calibration.

The old **36.72 / 27.33** figure used one seed and older OOF components. The
five-seed numbers above supersede it for comparing branch reliability. There
is no measured block-3 gain on the train proxy: the proposed `s=0.29` in
`artifacts/final/calibration.json` is an analytic projection for the benchmark,
not an observed CV score.

## M4 and M2 decisions

M4 v2 RNA-FM has one OOF seed only. With the freshly refitted A+G and the
three-branch OOF at seed 42, adding M4 at fixed weight 0.10 changed cluster
**36.58 → 36.41** and family **26.88 → 27.00**. At 0.20, scores were
**36.10 / 26.71**. Thus the tiny family gain at 0.10 is not an attractive
tradeoff against the cluster loss and one-seed uncertainty.
Its ten fold checkpoints are absent locally, so it cannot currently predict
unseen sequences. `multimolecule` licensing is also unresolved for this repo.
**Do not add M4 to the shipping branch config.** Its positive result against
the older branch A alone does not transfer to the current ensemble.

M2's ten OOF files were fetched from `origin/main` and independently scored.
M2 alone: **21.14 ± 0.53** cluster and **6.67 ± 5.24** family (seeds 42–46).
A 10% z-scored blend with honest branch A gives **34.26 ± 0.12** cluster and
**16.93 ± 1.48** family versus branch A's **34.36 ± 0.18 / 16.87 ± 1.29**.
No final inference weights ship. **Do not add M2 to the final model.**
