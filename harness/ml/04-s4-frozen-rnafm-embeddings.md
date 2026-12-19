# M-C: frozen RNA-FM embeddings. The answer is no.

Lane S4, step 1, 19.12 night. This is the yes/no number the brief
([`../team/02-brief-s4-representation.md`](../team/02-brief-s4-representation.md) §1)
asked for, on both protocols.

Provenance labels follow the `harness/` convention: `[measured]` ran here and is
reproducible from the scripts named below.

**Verdict `[measured]`: frozen `multimolecule/rnafm` embeddings do not raise ρ on
actives, under either protocol. Added to branch A they are worth −0.45 points
under `cluster` and +1.70 ± 0.10 under `family` (three paired seeds), and every
point of the family gain is block 1 and block 4 — block 2 falls, 2.74 → 2.43.**
The lane exists to raise ρ on actives. ρ on actives did not move on any of the
three cell types. So: no to M-C as a route to blocks 2 and 3; a real but modest
yes to it as cross-family robustness for blocks 1 and 4, which S1 may want.

## What was run

- `work/gpu/embed_rnafm.py` — forward pass, `output_hidden_states=True`, two
  masked mean-poolings: `last` (final hidden layer) and `midlate` (mean of
  `hidden_states[6..10]` of 12 layers). Special and padding tokens are excluded
  from the mean; sequences are 300–1000 nt and averaging over padding is wrong.
- `work/gpu/eval_embed.py` — ridge and LightGBM heads, folds from
  `artifacts/folds.npz`, scores from `src/scoring.py`.
- `work/gpu/detach.py` — starts either of the above in its own session, since
  macOS ships no `setsid(1)` and both jobs outlive the shell that starts them.

Hardware: local CPU, Apple Silicon, 8 cores, 8 GB. No GPU, no Colab. The forward
pass over all 1686 sequences took **1352 s (22.5 min)**, batch 4, longest first.
The LightGBM sweep took about 70 min for 7 feature sets × 2 protocols.

`multimolecule` needs a narrow dependency window: **torch 2.8.0 + transformers
5.27.1**, with `kernels` uninstalled. torch 2.16 removes `torch.jit.script`,
which `multimolecule.graph` calls at import; transformers < 5 lacks
`transformers.initialization`, which `multimolecule.models` imports. Both fail at
import, not at runtime, so they cost minutes rather than hours.

## `max_position_embeddings` — checked by hand, as the brief asked

`[measured]` **1026**, `num_hidden_layers` 12, `hidden_size` 640, 99.5M
parameters. Our longest sequence is 1000 nt → 1002 tokens, so it fits with 24
positions to spare. `embed_rnafm.py` additionally asserts, per batch, that the
tokenizer returned at least `len(longest sequence) + 1` tokens, and that no batch
exceeded `max_position_embeddings`. **Nothing was truncated.** This mattered
because length carries signal here ([`03-heorhii-scoring-and-experiments.md`](03-heorhii-scoring-and-experiments.md) §4)
and a silent truncation would not have shown up in the metric.

Loading prints `pooler.dense.*` as MISSING and `lm_head.*` / `ss_head.*` as
UNEXPECTED. That is correct and harmless: we pool ourselves and use no head, so
the newly initialised pooler is never called.

## The numbers, seed 42, both protocols

Reference: branch A is **35.42 ± 0.11 (`cluster`) / 18.61 ± 0.46 (`family`)** over
five seeds. Reproduced here at seed 42 as 35.52 / 18.09, which is inside that
spread both times — so the harness agrees with `src/evaluate.py`.

| Protocol | Feature set | Head | B1 | B2 | B3 | B4 | total | ρ mtubes | ρ tcell | ρ hepa |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cluster | A (2117f) | LGBM | 13.29 | 5.86 | 0.00 | 16.37 | **35.52** | +0.182 | +0.324 | +0.471 |
| cluster | last (640f) | ridge | 9.23 | 1.38 | 0.00 | 10.76 | 21.37 | +0.035 | +0.099 | +0.096 |
| cluster | midlate (640f) | ridge | 10.12 | 2.18 | 0.00 | 12.32 | 24.63 | −0.025 | +0.137 | +0.227 |
| cluster | A+last | LGBM | 13.17 | 5.64 | 0.00 | 16.29 | 35.11 | +0.161 | +0.301 | +0.478 |
| cluster | A+midlate | LGBM | 13.47 | 5.40 | 0.00 | 16.30 | 35.17 | +0.121 | +0.308 | +0.471 |
| cluster | A+both | LGBM | 13.25 | 5.44 | 0.00 | 16.39 | 35.07 | +0.149 | +0.302 | +0.455 |
| cluster | A+pca64 | LGBM | 13.21 | 5.85 | 0.00 | 16.48 | 35.54 | +0.195 | +0.306 | +0.474 |
| family | A (2117f) | LGBM | 5.43 | 2.43 | 0.00 | 10.23 | **18.09** | +0.012 | −0.252 | +0.393 |
| family | last (640f) | ridge | 1.66 | 0.67 | 0.00 | 4.70 | 7.03 | −0.034 | −0.097 | +0.112 |
| family | midlate (640f) | ridge | 3.68 | 1.47 | 0.00 | 7.98 | 13.13 | −0.160 | +0.009 | +0.236 |
| family | A+last | LGBM | 5.38 | 2.55 | 0.00 | 10.71 | 18.64 | +0.047 | −0.339 | +0.378 |
| family | A+midlate | LGBM | 6.08 | 2.42 | 0.00 | 11.14 | 19.64 | +0.017 | −0.260 | +0.386 |
| family | A+both | LGBM | 6.21 | 2.56 | 0.00 | 11.11 | 19.88 | +0.037 | −0.287 | +0.390 |
| family | A+pca64 | LGBM | 5.61 | 2.38 | 0.00 | 10.46 | 18.46 | −0.003 | −0.265 | +0.397 |

Raw table: `artifacts/s4_mc_results.csv`. Logs: `artifacts/eval_embed.log`,
`artifacts/embed_rnafm.log`. OOF: `artifacts/oof_s4_<set>_<protocol>.npy`, all
(1686, 3) through `cv.save_oof`.

`A+pca64` compresses both poolings to 64 PCA components before concatenation, on
the theory that `feature_fraction=0.3` over 2117 existing columns samples 1280
dense new ones too rarely to use them. The PCA basis is fit on all 1686 rows, so
it is transductive — unsupervised, no target involved, but not a clean held-out
number. It is a sensitivity check, not a headline, and it changed nothing.

## What the numbers say

1. **Embeddings alone are far weaker than k-mers.** 21.4 / 24.6 against 35.5
   under `cluster`; 7.0 / 13.1 against 18.1 under `family`. ρ on actives is
   0.04–0.23 against A's 0.18–0.47. This is the published expectation for frozen
   nucleotide-model embeddings on a dataset this small, and it held.
2. **`midlate` beats `last` consistently** — 24.6 vs 21.4 and 13.1 vs 7.0. The
   final layer is the most specialised to the pretraining objective; if anyone
   returns to this family of models, pool the middle, not the end.
3. **Added to A, they buy nothing under `cluster`**: −0.41, −0.35, −0.45, +0.02.
   Against a seed spread of ±0.11, the small losses are real; they are LightGBM
   spending splits on noise.
4. **Under `family` the total rises ~+1.8 at best (A+both, 19.88 vs 18.09), and
   every point of it is block 1 and block 4, not block 2.** ρ on actives: mtubes
   +0.012→+0.037, tcell −0.252→−0.287 (worse), hepa +0.393→+0.390 (flat). The
   family seed spread is ±0.46, and picking the best of four variants on the same
   data biases a single-seed number upward, so treat +1.8 as an upper bound even
   for what it does measure. See the seed check below.
5. **ρ on actives for tcell is negative under `family` in every variant,
   branch A included** (−0.25 to −0.34). This is not an embedding finding and it
   is the single most alarming number in the table: when families are disjoint,
   our tcell activity ranking is anti-correlated with the truth. Block 2 for
   tcell is not merely weak, it is pointed the wrong way. Whoever owns S3 should
   see this.

## Seed check on the only apparent gain — it is real, and it is not block 2

`[measured]` Seeds 42, 43, 44 under `family`, three sets. `artifacts/eval_seeds.log`.

| set | B1 | B2 | B3 | B4 | total | ρ mtubes | ρ tcell | ρ hepa |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 5.49 | **2.74** | 0.00 | 10.42 | 18.65 ± 0.67 | +0.059 | −0.266 | +0.398 |
| A+midlate | 6.16 | 2.44 | 0.00 | 11.11 | 19.71 ± 0.13 | +0.025 | −0.267 | +0.382 |
| A+both | 6.55 | 2.43 | 0.00 | 11.38 | **20.35 ± 0.57** | +0.004 | −0.250 | +0.391 |

Paired per seed, A+both − A is **+1.78, +1.73, +1.59** — three out of three, tight
around +1.70, so it is not seed noise. Under the family-disjoint protocol,
**frozen RNA-FM embeddings are worth about +1.7 points, and every point of it is
block 1 (+1.06) and block 4 (+0.96).**

**Block 2 goes down, 2.74 → 2.43.** ρ on actives per cell type: mtubes +0.059 →
+0.004 (worse), tcell −0.266 → −0.250 (still negative), hepa +0.398 → +0.391
(flat). Not one of the three axes improved.

The honest reading: the embeddings carry information that generalises **across
families** about *whether* an element is active and about the cell-type
discrimination axis — exactly where k-mers overfit to family identity, which is
the mechanism `01-lanes-final-night.md` §S2 predicted. They carry nothing about
*how strongly* an active element works. Since 33 of the 75 points hang on that
second question and only this lane was pointed at it, M-C answers the lane's
question with no.

Whether +1.7 under `family` is worth −0.45 under `cluster` is a judgement about
how the organizers cut the benchmark, which nobody on this team knows. It is a
call for S1 at integration, not for this lane. The OOF files are there either way.

## Licence — flagged, not resolved

`multimolecule` is **AGPL-3.0**, and the partner is a pharma company. Nothing in
this track commits weights: they live in the HuggingFace cache
(`multimolecule/rnafm`, revision `7d6e73ad3b48e042b378f9a788a56ccb4d573a27`,
~380 MB), and `artifacts/embed/*.npy` is gitignored. The scripts under
`work/gpu/` import `multimolecule` but contain none of its code.

Since M-C says no, the question is moot for the submission as it stands, and
there is no reason to take the licence decision tonight. If anyone revives this
track, it has to be decided **before** the code ships, not on the day.

## Why step 2 was not started on this evidence

The brief's order is hard and each step is cheaper than the next. Step 1 returned
no, so M-B (multi-task CNN) is not started on momentum. What it would take to
justify starting it is in the lane report; the short version is that M-B is a
different hypothesis — supervised multi-task training with masked pooling rather
than a frozen general-purpose encoder — and this result does not falsify it, it
just removes the cheap evidence that would have supported it.
