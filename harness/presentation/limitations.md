# Limitations and failure modes

Running list. **Everyone appends, from hour 0.** One line is enough; polish comes later.
This file is a scored deliverable, not housekeeping.

Format: what the limitation is, and what it means for someone who would use our model.

---

## Data and validation

**Cluster-based cross-validation barely groups anything.** 1686 sequences fall into 1522
identity clusters — 1.11 sequences per cluster — so `GroupKFold` on `cluster` behaves
close to a random split. We report a second protocol grouped by taxonomic family, with
Picornaviridae as its own leave-one-family-out fold, and the gap between the two is the
honest measure of how much of our score is homology.
**Measured 19.12 on branch A, five seeds: 35.42 ± 0.11 on cluster, 19.07 ± 0.42 with
Picornaviridae held out, and 18.61 ± 0.46 when no family straddles a fold at all — a gap
of 16.8 points, so the cluster protocol flatters us by 47%.** Per block,
the family protocol retains 42% of block 1, 49% of block 2 and 65% of block 4: judging
*whether* an element is active turns out to be largely family recognition, while judging
*which cell type* prefers it transfers better. Quote both numbers or quote the family one.

**Seed variance is negligible here; protocol variance is everything.** ±0.11 across five
seeds on cluster-CV, against a 16.35-point protocol gap. Keep reporting seeds, but do not
mistake a tight seed spread for a reliable model — on this task it says nothing about
generalisation.

**42% of the training set is Picornaviridae.** Taxonomic imbalance is the main route to a
model that has learned virus family rather than IRES biology. The benchmark is stated by
the organizers to contain several IRES types, so family generalization matters.

**Held-out Picornaviridae leaves almost no positives to learn from.** Measured 19.12: with
Picornaviridae as its own fold, the training side retains **3** active sequences for
myotubes and **3** for T cells. So 204 of 207 myotube actives are picornaviral. The
family protocol is therefore not a mild tightening of the cluster protocol — for two of the
three cell types it asks the model to predict a phenotype it has three examples of. Read the
family number as a floor, the cluster number as a ceiling, and the truth as somewhere
between.

**Length alone scores 29.75 of 75, because it proxies virus family.** Measured 19.12. A
LightGBM on the single feature `length` reaches 83% of our block 1 and 76% of our block 4,
and a *higher* block 2 than the full 2117-feature model. The dependence is not monotone but
a band: activity in myotubes and T cells is zero below 500 nt, peaks at 700–800, and returns
to zero above 900 — and enteroviral 5'UTRs have a median length of 741–745 nt. Removing
length costs only −2.17 points and the no-length model still clearly beats the length-only
control inside narrow length strata, so content is not merely re-reading length. But any
benchmark whose length distribution differs from training will hurt us, and a 740-nt
sequence that is *not* enteroviral will be scored too high.

**Taxonomy in the training file is inferred, not sourced.** The README says so explicitly.
We use it as an auxiliary target and for CV stratification, never as a model input.

**No taxonomy at inference.** The benchmark gives `guid` and `sequence` only, so the
strongest signal in the training data has to be reconstructed from sequence by a proxy
classifier — which adds its own error, and whose out-of-fold predictions must be used or
the whole evaluation inflates.

## The target

**Block 3 is near-unreachable, and we treat it as such.** Full marks require predicting
active elements to within assay noise. Beating the constant predictor at all requires
Pearson r among actives around 0.5 for roughly one point in five per cell type. We spend
exactly the cost of an affine calibration on it, which is safe because blocks 1, 2 and 4
are rank-based and an affine transform with a shared slope leaves them untouched.

**Blocks 2 and 3 are one quantity, so block 3 is reachable — just not cheaply.** Derived
19.12 from the leaflet's own definition of `R_hi`: after correct calibration the achievable
error is `R_hi·√(1−ρ²)`, where ρ is Spearman among actives, the very thing block 2 scores.
So the two blocks are governed by one number and are worth 33 points together, and at high ρ
block 3 pays *more* per unit of ρ than block 2 does (0.8 → 0.9 is +1.8 on block 2, +3.3 on
block 3). This refines the entry above rather than contradicting it: block 3 stays near zero
at the ρ ≈ 0.32 we currently reach, but it is not a separate target to abandon.

**The bias term in that identity is unmeasurable from training data.** The full form is
`√(R_hi²(1−ρ²) + b²ρ²)`, where `b` is the offset between the benchmark actives' mean and κ.
At ρ → 1 it becomes the error floor: `b = 0.2` turns a projected 11.4 points into 8.6. We
cannot estimate `b` — the training split's constant-κ RMSE already exceeds the leaflet
`R_hi`, so the proxy cannot see block 3 at all.

**The published ceiling for continuous IRES activity regression is Spearman ≈ 0.30**
(Gritsenko 2017, R² = 0.18). Anything far above that on a comparable split should be read
as leakage, not success.

**No deep-learning model for continuous IRES activity has ever been published**, and no
cell-type-specific IRES model exists at all. We are not matching a known state of the art;
there isn't one.

## Biology

**The hepatocyte anticorrelation is now largely explained, and partly still an artifact
risk.** Activity in hepatocytes anticorrelates with myotubes and T cells (−0.36 and −0.38),
the dominant structure in the data. Measured 19.12: the contrast tracks **IRES class**. The
two Flaviviridae genera, carrying HCV-like type III IRES, are active in **zero** of 43
sequences in myotubes and T cells and in 46–71% of them in hepatocytes; enteroviruses, type
I, run the other way. Controlling for length leaves the anticorrelation intact (−0.357 →
−0.340), so length is not mediating it. Liver tropism of HCV-like IRES is well documented,
so the sign flip is no longer unexplained — but it is a flip between *virus classes*, not a
flip of one element across tissues, which is what the literature says is rare. What stays
unquantified is the additive contribution of normalizing against a reference whose own
activity differs by cell line, and of cryptic promoter or splicing activity in the
construct, which is itself cell-type-specific. See `biology/01-heorhii-ires-type-tropism.md`.

**No published data compares ITAF levels across these three cell types.** Our cell-type
reasoning rests on the general ITAF mechanism, not on measurements in myotubes, CD8+ T
cells and hepatocytes specifically.

**Linear versus circular reporter is unresolved.** The task itself warns that activity in a
linear bicistronic reporter poorly predicts the circular context, which is the actual
application. We asked and did not get an answer before the deadline.

## Model and deployment

**Cell-type transfer is not demonstrated.** With three cell types in training, any
conditioning on an expression-derived descriptor has three points to learn from and will
behave as a lookup over three names. We do not claim zero-shot transfer to a fourth type.

**Hepatocytes are our worst-modelled cell type, and we know why.** Measured 19.12: inside
narrow length strata the model's Spearman is 0.12–0.69 for hepatocytes against a steady
0.53–0.82 for myotubes and T cells, and in the 383–491 nt stratum a length-only control
(0.341) *beats* the full model (0.146). The liver axis rests on 43 Flaviviridae sequences
against 292 enteroviruses, so there is too little content signal to learn and the model
leans on length instead. Since hepatocytes sit on two of the three block 4 pairs, this is a
limitation of block 4 as much as of block 2.

**Our blend weights were tuned on the data they are scored on — and we measured what that
costs: +0.09 points.** The +1.02 gain from adding branch G was chosen on the same
out-of-fold matrix used to report the result, so we ran the nested protocol (19.12, 20:28).
Scoring each cluster fold with constants fitted on the other four, against the same fold
with constants fitted on all five: 38.62 ± 1.72 against 38.71 ± 1.70, a paired optimism of
**+0.09 ± 0.14** on a 38-point number. Both `nu` come out identical in all five folds;
only `lambda` moves, by one grid step. **This limitation is closed, and the closing is
itself the point:** what makes our headline optimistic is the protocol, not the tuning —
21 points against 0.09, a factor of 230. Anyone worrying about hyperparameter overfitting
here is worrying about the wrong thing by two orders of magnitude.

**Our block 3 number is a projection, not a measurement, and we caught ourselves quoting
it as one.** Scored directly, block 3 is **0.00 / 15** for every full branch we have, on
both protocols. That is not a model failure: the leaflet defines `R_hi` on the *benchmark*
actives, and the training actives are more dispersed than the benchmark by construction,
so even a perfectly calibrated prediction clips to zero points on a training proxy. To say
anything at all we project analytically from rho. The cost of blurring the two showed up in
our own log — a recorded 38.13 that does not reproduce (36.45 on re-scoring), where the
missing 1.68 was exactly a projected block 3 written down as measured. Everything now
prints both numbers, labelled. **What we actually know about block 3 on the benchmark is
nothing; what we can defend is a floor of 0.00 and an estimate of ~1.5.**

**The calibration scale was not fitted at all, because it could not be.** Block 3's
training proxy is degenerate — the constant-kappa RMSE on train already exceeds the
leaflet `R_hi`, so every candidate scale scores 0.000 — and the analytic reading through
`rmse_at(rho)` is invariant under rescaling by construction. The shipped 0.05 came out of
that flat sweep and was an arbitrary pick. The replacement, 0.20, is derived
(`amplitude = rho · R_hi`, one shared value across cell types because per-cell scales cost
more on block 4 than they buy on block 3), and the whole plausible range 0.14–0.26 is worth
under a quarter of a point either way. We are declaring this a number we reasoned to, not
one we measured.

**Under a family-disjoint split our T-cell predictions are anticorrelated with the truth.**
rho on actives goes +0.414 (cluster) → **−0.259** (family); myotubes go +0.248 → +0.076.
Only hepatocytes survive, +0.512 → +0.401, and they survive because Flaviviridae sit on
both sides of the split while Picornaviridae do not. Holding out Picornaviridae leaves
**3** active T-cell sequences in training, so the honest statement is not "the model is
poor on T cells out of family" but "we have not tested whether it can learn T cells at
all". If the benchmark's 430 sequences are family-disjoint from training, two of our three
cell-type axes carry no signal we have demonstrated.

**Independent check on branch A + G blend optimism (Heorhii, 19.12):** Nested selection on
`nu_shared`, `nu_cell` alone gives **+0.386** against the **+0.620** the sweep claimed (38%
smaller), with per-fold picks `(1.0, 0.4)` three times and `(1.0, 0.5)` / `(0.7, 0.3)` once
each — confirming that precision in these scalars is false and the shipped `(1.5, 0.6)` sits
within noise. The block-3 scale is no longer implicated: it is derived from `rho` and `R_hi`,
not swept. Still open: the nested check covers the cluster protocol only.

**Assay noise bounds what any model can reach.** In comparable MPRA work, models reach
Spearman 0.14–0.28 against a replicate ceiling of 0.40. We do not know this assay's
replicate ceiling — we asked and did not get the number.

## Validation process

**Our best reported number, 38.13, is not fully measured.** Re-scored independently with
`src/check_oof.py` on 19.12 at 20:19, the matrix behind it (`artifacts/oof_best.npy`) gives
**36.45 / 75** on the cluster protocol. The missing 1.68 is block 3, projected analytically
in the experiment log. The scorer assigns it 0.00.

For the same ensemble in a single run (seed 42), the [19 Dec 20:28 experiment
log](../ml/02-experiment-log.md) reports **36.80 / 75 by cluster** and
**16.65 / 75 by family**. These are internal scores. One run cannot establish
variability across seeds. The **18.61 ± 0.46** family score above belongs to
the separate five-seed branch A summary and should be read alongside its
cluster score of **35.42 ± 0.11**.

**Block 3 is effectively unscored by our three-cell models.** Every full-trio artifact we
hold scores block 3 = 0.00, because the RMSE on actives never gets under the leaflet's
`R_hi`. The only exceptions in the whole repository are the single-cell-type bonus models:
on the regenerated 5-seed ensembles, tcell 0.204 and hepa 0.114 of 5.00, mtubes still 0.00.

**And the reason is a threshold, not the models.** `R_hi` was computed on the benchmark
actives, which are tighter than the training actives. The constant-kappa RMSE on *training*
actives is 0.661 / 0.768 / 0.435 against `R_hi` 0.491 / 0.698 / 0.386, so on our proxy a
model must beat the constant predictor by 26% / 9% / 11% before block 3 pays anything at
all — rho among actives of at least 0.67 / 0.44 / 0.45. The bonus lane reaches 0.244 /
0.478 / 0.503 and therefore clears the bar for two cell types of three. **Our training
proxy understates block 3 for every branch**, and the shipped model's 0.00 is partly this
artifact and partly a calibration scale shared across three cell types, which is by
construction wrong for each of them.

**Branch G carries almost no myotube-specific signal.** Its predicted myotube column
correlates better with the true T-cell column (+0.552) than with the true myotube column
(+0.540). The two truths correlate +0.74, so this is not a scrambled matrix — it is a
column that has learned the shared axis and not the cell type. It is consistent with
branch G's block 4 collapsing to 10.21.

**We cannot prove row order from an OOF file.** A `.npy` carries no guids, so for any
matrix handed over without a guid sidecar the row order is only inferred — from the fact
that a permuted matrix would not correlate with the truth at all. Every number in this deck
rests on that inference for the branches that shipped no sidecar.

**We cannot prove, from a matrix alone, that a model never saw its own row.** The validator
proves the structural half (folds cover all 1686 rows exactly once, no gaps, no overlaps)
and tests the behavioural half (Spearman against truth below 0.95, where in-sample fit
reads 0.98+). Neither inspects the training procedure. Our defence against a leaked
`family` / `cluster` / `log2_*` / `active_*` feature is that the family-disjoint score
degrades to 53% of the cluster score, as an honest model should — not a proof.

**The bonus specialist gains do not transfer reliably across families.** On cluster CV,
the single-cell models gain +0.23 / +0.45 / +0.11 bonus points for mtubes / tcell / hepa
over the main model (seeds 42–46). On family CV, those differences are −0.16 / +0.00 /
+0.08. This branch must not be presented as a general improvement without both protocols.

**For myotubes and T cells the family protocol is not a weak test — it is no test.**
Measured 19.12 on the fold file itself: 204 of 207 myotube actives and 297 of 300 T-cell
actives are Picornaviridae, which under the `family` split is fold 0 in its entirety. So
fold 0 asks the model to recognise a phenotype in 204 rows having seen **three** examples,
and folds 1–4 contain 0, 1, 2 and 0 actives respectively — nothing to score, and blocks 2
and 3 see actives only. The control that settles it: the **main branch's own column, on
the same folds with the same calibration, scores 0.45 and 0.00 out of 9**, collapsing
together with the specialist. Hepatocytes, whose actives spread across families, keep 81%
of their cluster score. Quote the mtubes and tcell family figures as *unmeasurable*, never
as the model's ability.

**A near-empty calibration fold produced a confident wrong answer, and only an independent
validator caught it.** The bonus calibration scale is `rho·R_hi / sd` over the other folds'
actives; with three actives outside fold 0, `sd` collapsed, the scale exploded, and 706
rows came out at ±500 log2 — the tcell family matrix correlated with the truth at **−0.54**.
It cost nothing in points, because the blocks were zero either way, but a matrix that is
confidently backwards is exactly what would poison a blend. Fixed with a minimum-actives
guard and a spread cap; the cluster numbers are byte-identical after the fix, which is how
we know the guards are inert where there is data. The general lesson for the deck: **our
own scores never flagged this. A separate checker did.**

**Our tcell activity ranking is anti-correlated with the truth once families are
disjoint.** Under the `family` protocol, ρ among the true actives for tcell is **−0.266**
for branch A (seeds 42–44), and it stays between −0.20 and −0.34 for every variant lane S4
measured, embeddings included. Under `cluster` the same quantity is +0.32. Block 2 for
tcell is therefore not merely weak off-family — it is pointed the wrong way, and its
contribution is being floored at 0 by the scorer rather than earned. 300 tcell actives in
1686 rows, concentrated in a few families, is the likely cause. We do not have a fix;
we have the measurement. See `harness/ml/04-s4-frozen-rnafm-embeddings.md`.

**Frozen pretrained RNA embeddings did not help the quantity we needed.** Lane S4 ran
`multimolecule/rnafm` (99.5M params, 1026 positions, nothing truncated — verified) over all
1686 sequences and added two mean-poolings to branch A. On their own the embeddings score
21.4 / 24.6 (`cluster`) against branch A's 35.5, and 7.0 / 13.1 (`family`) against 18.1.
Added to branch A they cost −0.45 under `cluster` and gain +1.70 ± 0.10 under `family`
(three paired seeds) — but that gain is entirely blocks 1 and 4; block 2 falls 2.74 → 2.43
and ρ on actives improves on none of the three cell types. This is the published
expectation for frozen nucleotide-model embeddings on ~1700 examples, and it held. The
neural branches (M-B, M-E) were not started: the kill-gate was 03:30 and the cheap evidence
that would have motivated them came back negative.

**A dependency window, worth saying out loud as a failure mode.** `multimolecule` imports
only under torch 2.8.0 + transformers 5.27.1 with `kernels` uninstalled: torch ≥ 2.16 drops
`torch.jit.script`, which it calls at import time, and transformers < 5 lacks
`transformers.initialization`. Both fail at import. Anyone reproducing this needs the pin.

**Fine-tuning the RNA model helped, but only on the protocol that matters, and it never
reached the submission.** Lane M4 fine-tuned RNA-FM end to end on the A100 (top 4 of 12
layers unfrozen, learnable mix over all hidden states, per-cell standardized loss,
checkpoint selection on the competition blocks rather than MSE). It scores 28.63 `cluster` /
17.37 `family` against branch A's 35.84 / 19.05 — **worse standalone on both** — yet it
retains **61 %** of its cluster score across the family split where branch A retains 53 %,
and it is the only artefact whose block 2 is *higher* under the strict protocol
(3.16 against 2.83). Blended into branch A it is worth **+1.78 on `family` and −0.06 on
`cluster`**. Two honest qualifications: it was run at **one seed**, so it does not meet our
own rule 6 (mean ± std), and the correct comparison is not against branch A alone but
against branch A plus *frozen* embeddings (19.64 `family`), which leaves the fine-tuning
worth **+1.19** for a GPU night. Full account: `harness/ml/07-m4-rnafm-finetune.md`.

**We lost the GPU to a tooling failure, not to a modelling one.** At 23:13 the channel
driving the Colab notebook stopped executing cells — a cell containing only `print("ping")`
hung for the full 1800-second limit, twice, having never run. Seeds 43 and 44 were never
launched, and the ten 138 MB checkpoints stayed in Drive, unreachable from the repository.
The consequence is concrete and worth stating in the deck: **this branch has a measured
out-of-fold result and no weights**, and a model whose weights do not ship cannot score an
unseen sequence, so it could not enter the submission whatever its numbers said. Checkpoint
early and checkpoint *to somewhere you can actually fetch from* is the lesson; we did the
first and not the second.

**The 1024-position worry was real but did not bite.** Checked directly rather than
assumed: `max_position_embeddings` is **1026**, and our longest sequence tokenizes to
**1002** (1000 nt + BOS + EOS) — a 24-position margin, nothing truncated. It would bite
silently on any benchmark sequence over 1024 nt, which is why the inference path asserts
tokenized length instead of trusting it.

**An unresolved licence, stated rather than quietly accepted.** `multimolecule`, which
supplies the RNA-FM weights and tokenizer for both the frozen-embedding and the fine-tuned
branch, is **AGPL-3.0**, and that propagates to a repository that ships it. We flagged this
at the start of the lane and did not resolve it; it is a reason the clean fallback is
branch A alone.

**A multi-task dilated CNN from scratch (M2) collapsed on hepatocytes and lost to length
alone.** Measured 20.12 across five seeds with honest inner early stopping (`work/gpu/m2_cnn.py`,
L4 GPU): **21.14 ± 0.53** on `cluster` (below length-only 29.75 and LightGBM 34.36 ± 0.18) and
**6.67 ± 5.24** on `family`. On hepatocytes — the only cell type certified across all five
family folds — active Spearman was **+0.031 ± 0.026** (`cluster`) and **+0.016 ± 0.058**
(`family`, 5-seed ensemble −0.026). Blending M2 into LightGBM appeared to lift `family` total
(17.34 → 20.74 at w=0.4), but this was a validation trap: certified hepatocyte ρ *fell*
from +0.429 to +0.310, and the apparent gain came solely from length-tracking predictions
masking the 3-active fold-0 degeneracy in mtubes/tcell. Rejected.

**Honest early stopping revealed a 1.1–1.8 point leak and 3x wider family variance.**
When LightGBM early stopping watched the held-out fold (`outer-es`), branch A read
35.42 ± 0.11 (`cluster`) / 18.61 ± 0.46 (`family`) / 19.04 (`lofo`). Moving early stopping
to an inner split of the training fold drops the honest baseline to **34.36 ± 0.18** /
**16.87 ± 1.29** / **17.27 ± 1.25** — exposing ±1.3 seed noise on strict splits.

**High-dimensional local window features diluted rather than helped at N = 1686.** Adding
80 dinucleotide-background-normalized 20-nt sliding-window features (`src/features_local.py`)
yielded a clean null across five seeds (`cluster` 34.41 ± 0.30 vs 34.36; `family` 16.72 ± 0.62
vs 16.87, `hepa_rho` +0.414 vs +0.415). By contrast, 16 compact mechanism-backed Tier-A motif
features (`(CCT){2,}`, `ACACTCC`, PCBP SELEX; `src/features_motifs.py`) added **+0.42** on
`cluster` (34.78 ± 0.29) and lifted `family` B2 (+0.10), while cross-cell head coupling
(`oof_feat` 35.00 ± 0.16; `pooled_mt` 35.18 ± 0.22) added up to **+0.82** on `cluster`
(**36.26** combined 5-seed ensemble vs 35.25 base) and lifted 5-seed ensemble family
`hepa_rho` from +0.429 to **+0.446** — though no tree coupling can rescue family fold 0's
3-active mtubes/tcell split without new training data.

**External MPRA pretraining (`GSE74277`, 42,494 clean 174-nt oligos) gave negative transfer.**
Measured 20.12 (seed 42, `harness/ml/08-external-pretrain.md`). After stripping constant
18-nt/20-nt synthetic primers, filtering cryptic DNA promoter and splicing false positives,
and dropping all 2,323 oligos sharing any 25-mer with our 1,686 training sequences, Stage-1
pretraining of `BranchCNN` converged cleanly to `val ρ = 0.315` (`AP = 0.495` vs `0.178`
baseline) on locus-grouped held-out external oligos. Yet fine-tuning that backbone on our
1,686 sequences scored **worse than training the exact same `BranchCNN` from scratch** on
every metric (`cluster`: `21.21` vs `24.14`, active `ρ̄ = 0.131` vs `0.197`; `family`:
`0.80` vs `4.87`, `tcell ρ = +0.081` vs `+0.235`; frozen Stage-1 embeddings + Ridge: `0.61`
on `family`), and added nothing to the ensemble stack. Simply adding 25× more external MPRA
rows does not break the `ρ ≈ 0.44` ceiling when the external assay differs in length
(174-nt linear fragments vs 300–1000-nt circular IRESs) and cell context (single H1299 line
vs the hepatocyte/myotube/T-cell ITAF contrast).

**Final ensemble check updates the T-cell limitation.** The negative T-cell
active ranking above describes the older LightGBM model alone. With equal-weight
rank and delta branches, five-seed family OOF active Spearman is **+0.125 ± 0.030**
for T cells and **+0.265 ± 0.013 / +0.448 ± 0.008** for myotubes/hepatocytes.
The family fold is still structurally weak: nearly all active myotube and T-cell
examples are in Picornaviridae, so this positive OOF signal is not a guarantee
for unseen families. Cluster score **36.56 ± 0.05** and family score
**27.26 ± 0.23** are from five fixed seeds and shared folds; train-proxy block 3
remains zero. The 12-sequence synthetic inference self-test passed, but the
benchmark labels are withheld. See `harness/ml/09-codex-final-ensemble-validation.md`.
**The bonus numbers we quote were inflated until 02:00, and the corrected ones are lower.**
`bonus.py` early-stopped LightGBM against the held-out fold, so the round count was chosen
on the labels that fold then contributed to the out-of-fold matrix -- the same leak an
outside audit found in four other evaluators. Fixed by early-stopping on an inner 80/20
split of each fold's training rows. Measured on the same seed and folds: cluster
3.888 -> **3.590**, family 2.968 -> **2.989**. The leak bought almost nothing in block 1
but moved rho from 0.525 to 0.559, and blocks 2 and 3 both read rho. Quote 3.59 / 2.99.
The comparisons between configurations survive, because both arms carried the same bias.

**The bonus task has a ceiling of 8.81 of 9, and it is the assay's, not ours.** Full marks
on block 3 require `RMSE <= R_lo = 0.1247`, which the leaflet defines as the assay's own
replicate error (15 % RSD over n=3). An oracle that knows the true biological mean exactly,
run through the official formulas over 200 noise draws, scores block1 2.97, block2 2.85,
block3 2.99 — **8.81 / 9**. The maximum attainable Spearman among actives is
`sqrt(R_hi^2 - R_lo^2)/R_hi = 0.946`. Our hepa specialist sits at 0.540, about 57 % of what
the measurement permits. Say this before anyone asks why the bonus number is not 9.

**Three feature hypotheses were tested on the hepa specialist and all three returned zero.**
367 positional and geometric descriptors (trinucleotides in five bins along the element,
local folding in 80-nt windows, polypyrimidine tract geometry and its spacing to the
nearest AUG): 3.838 against 3.836 on cluster CV. 121 descriptors from mining the
base-pair-probability matrix the pipeline was already computing and discarding, plus
**circular folding** — the topology the assay actually uses, which no published IRES model
applies: 3.811. Both together: 3.838. Seed spread is ±0.07, so these are zeros rather than
small gains. The honest reading is that 2117 features already exhaust what this
representation holds on 895 actives, and that the published claim about bpp features being
the largest single jump does not reproduce here.

**The one real gain of the final night was a mispriced objective, not a model.** The
per-fold mix search valued a unit of rho at 3.00 when the scoring pays 5.70 for it, because
block 3 is a function of rho that the search ignored (`d(block3)/d(rho) = 2.70` at our rho).
Fixing the price moved the bonus from 3.742 to 3.836 on cluster CV, replicated at +0.094,
+0.093 and +0.119 on three independent feature sets. On the family protocol it is flat
(+0.033 and −0.009). Worth saying out loud: the night's measurable progress came from
reading the scoring function more carefully, and three days of feature engineering came to
nothing — that is the honest shape of this result.

**The calibration is exhausted, and we can prove it.** Our RMSE among train actives is
0.3789; a perfect affine calibration at the same rho would give 0.3784. The remaining
headroom in calibration is 0.006 of a point. Any future work that is not about rho is
wasted on this task.

**`core.autocrlf=true` silently destroys the shipped weights on Windows.** LightGBM's text
boosters arrive CRLF on a default Windows clone and the parser rejects them with
`Model format error, expect a tree here`; inference was dead on arrival for any judge on
Windows and invisible from macOS or Colab. Fixed with `.gitattributes`. A reproducibility
deliverable that was never cloned on a second operating system is not a tested deliverable.

---

## To add as we go

- Runtime and memory of the shipped pipeline, and whether inference needs a GPU
- Which features turned out to carry the signal, and whether any has a mechanism
- Anything that failed: wrong architectures, libraries that would not install, dead ends

## Shipped vs measured, stated before anyone asks (20.12, 10:30)

Three gaps between what we measured and what the frozen repository actually runs. All three
are ours to state, not theirs to find. Detail and numbers: `harness/ml/09-shipped-vs-measured-audit.md`.

1. **Our headline numbers are five-seed ensembles; the shipped main model is one seed.**
   The experiment log scores everything against `Base 35.25 / 17.34`, which is a five-seed
   ensemble, while `artifacts/final/calibration.json` says `"seed": 42` and ships nine
   boosters. Single-seed means are `34.36 / 16.87`. Unless the seed ensemble lands before
   the freeze, the number to quote for the submitted model is the single-seed one.
2. **The CPU stack our own log recommends is not shipped.** `50/50 feat_motifs +
   pooled_mt_motifs` is logged as "+0.86, keep and recommend for the final CPU stack", but
   that gain is cluster-only — on the family protocol it is 17.11 against 17.34, i.e.
   **−0.23** — and it is not executable at inference: no weights for either branch exist on
   disk and the branch registry holds only `lightgbm` and `rnafm`.
3. **The M2 complementarity is a measurement, not a model.** Blending the CNN into the
   mtubes and tcell heads at w = 0.4 is worth +2.97 on the family protocol with no cluster
   cost, which is the largest family-protocol gain we found. No checkpoint was ever
   serialised, so it ships as a finding and a recommendation for whoever continues this,
   not as part of the submission.
