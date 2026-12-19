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

**Our blend weights were tuned on the data they are scored on — measured, and a third of
the gain was optimism.** Nested selection, 19.12 22:48: choosing `nu` on four folds and
scoring the fifth gives **+0.386** against the **+0.620** the sweep claimed. The gain
survives, 38% smaller. Per-fold picks disagreed — (1.0, 0.4) three times, (1.0, 0.5) and
(0.7, 0.3) once each — which is what a noisy objective looks like, and the shipped weights
(1.5, 0.6) land within noise of the sweep optimum, so precision in these scalars is false.
The cluster bootstrap (400 resamples, gain positive in 100%) tested stability, not
generalisation, and we should have said so at the time rather than after measuring. The
block-3 scale is no longer implicated: it is now derived from rho and R_hi, not swept.
Still open: the nested check covers the cluster protocol only.

**Assay noise bounds what any model can reach.** In comparable MPRA work, models reach
Spearman 0.14–0.28 against a replicate ceiling of 0.40. We do not know this assay's
replicate ceiling — we asked and did not get the number.

---

## To add as we go

- Runtime and memory of the shipped pipeline, and whether inference needs a GPU
- Which features turned out to carry the signal, and whether any has a mechanism
- Anything that failed: wrong architectures, libraries that would not install, dead ends
