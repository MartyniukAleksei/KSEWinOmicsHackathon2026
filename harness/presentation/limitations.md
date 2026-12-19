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

**42% of the training set is Picornaviridae.** Taxonomic imbalance is the main route to a
model that has learned virus family rather than IRES biology. The benchmark is stated by
the organizers to contain several IRES types, so family generalization matters.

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

**The published ceiling for continuous IRES activity regression is Spearman ≈ 0.30**
(Gritsenko 2017, R² = 0.18). Anything far above that on a comparable split should be read
as leakage, not success.

**No deep-learning model for continuous IRES activity has ever been published**, and no
cell-type-specific IRES model exists at all. We are not matching a known state of the art;
there isn't one.

## Biology

**The hepatocyte anticorrelation is undocumented and may be an artifact.** Activity in
hepatocytes anticorrelates with myotubes and T cells (−0.36 and −0.38). This is the
dominant structure in the data and we model it, but no published work reports a sign flip
of IRES activity between tissues — viral IRESs are reported as *less* cell-type-variable
than cellular ones, and the ITAF mechanism predicts rescaled-but-correlated activity. Two
candidate explanations we can neither confirm nor rule out: normalization against a
reference whose own activity differs by cell line, and cryptic promoter or splicing
activity in the construct, which is itself cell-type-specific.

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

**Assay noise bounds what any model can reach.** In comparable MPRA work, models reach
Spearman 0.14–0.28 against a replicate ceiling of 0.40. We do not know this assay's
replicate ceiling — we asked and did not get the number.

---

## To add as we go

- Runtime and memory of the shipped pipeline, and whether inference needs a GPU
- Which features turned out to carry the signal, and whether any has a mechanism
- Anything that failed: wrong architectures, libraries that would not install, dead ends
