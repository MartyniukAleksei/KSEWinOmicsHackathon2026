# biology/

The biology we need in order to reason about the task, and to defend our choices.

This block is not decoration. The presentation is judged on **clarity and biological
reasoning**, and a team of ML engineers that can say *why* a feature should matter will
score above one that only reports AUPRC.

**Belongs here:** IRES mechanism and the structural classes, ITAFs and which classes depend
on which factors, cell-type biology of myotubes / CD8+ T cells / hepatocytes, the
hepatocyte anticorrelation investigation, biological interpretation of whatever the model
finds predictive, notes from the literature with citations.

**Does not belong here:** model architectures (`ml/`), slide drafts (`presentation/`).

## What is worth writing down first

1. **The hepatocyte anticorrelation.** Activity in hepatocytes anticorrelates with myotubes
   and T cells (Spearman −0.36 and −0.38 over 1598 sequences). This is the dominant
   structure in the data and it is **not documented anywhere in the literature** — viral
   IRESs are reported as *less* cell-type-variable than cellular ones, and the ITAF
   mechanism predicts rescaled-but-correlated activity, not a sign flip. The mentor did not
   address it. Two candidate explanations to test and write up: per-cell-line normalization
   against a reference whose own activity differs by cell line, and cryptic promoter or
   splicing activity in the bicistronic construct, which is itself cell-type-specific.
2. **IRES classes present in the training set** and which ITAFs each is known to need —
   this is what justifies per-cell-type heads rather than one model with offsets.
3. **Whether a feature the model likes has a mechanism.** Poly-U and C/U-rich k-mers map
   onto hnRNP C1/C2, PCBP-1/2 and PTB-1 binding; that sentence is worth a slide.

## Honest framing

Several things here have no published answer. No study compares ITAF levels or IRES
activity across these three cell types; no cell-type-specific IRES model exists. Say so
plainly rather than filling the gap — an explicit gap reads as rigour, a confident guess
that a judge can falsify does not.
