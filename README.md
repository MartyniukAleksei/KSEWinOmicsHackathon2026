# KSE Winter Omics Hackathon 2026 — Finding New IRES Elements for Circular RNA

Partner: **Yuria-Pharm (YP Biotech)**

This repository holds the task description and the dataset for the KSE Winter Omics Hackathon 2026 challenge: design of  *in silico* screening pipeline that takes an arbitrary RNA sequence and a target cell type and predicts
the sequence's activity as an **IRES** (internal ribosome entry site), expressed **relative to a
PV IRES reference variant**, at a scale usable for metagenomic screening.

## Repository contents

```
Task/        Winter Omics Hackathon — IRES for circRNA CellTypes-UpdatedScoring.docx
Data/        WinOmicsHack_YP_IRES_train.tsv      MPRA training set (organizer-provided)
Submission/  submission_template.csv             empty submission template
             scoring_leaflet.pdf                 exact scoring formulas and constants
```

## Data

### Training set — `Data/WinOmicsHack_YP_IRES_train.tsv`

MPRA measurements from YP Biotech of relative potency vs. a PV IRES variant in three cell
types: **mtubes** (myotubes), **tcell**, **hepa** (hepatocytes).

- 1,686 sequences, grouped into 1,522 sequence-identity clusters
- 1,598 sequences measured in all three cell types; 88 measured in two

- Taxonomy is inferred and not soourced from the original sequence sources


| column                                              | meaning                                                           |
| --------------------------------------------------- | ----------------------------------------------------------------- |
| `guid`                                              | sequence identifier                                               |
| `sequence`                                          | RNA element, DNA alphabet                                         |
| `length`, `cluster`                                 | length in nt; identity cluster id (**use for grouped CV splits**) |
| `rel_mtubes`, `rel_tcell`, `rel_hepa`               | measured activity relative to PV IRES (ratio)                     |
| `log2_mtubes`, `log2_tcell`, `log2_hepa`            | log2 of the above                                                 |
| `active_*`                                          | 1 if `log2 > 0`                                                   |
| `n_celltypes_active`, `n_celltypes_measured`        | summary counts                                                    |
| `organism`, `approx_organism`, `family`, `taxonomy` | inferred annotation (should be checked)                           |


## Deliverables

**Warm-up (not scored).** Assembled training set: composition table (positives/negatives by
source), a paragraph each on positive- and negative-set strategy, and distributions of length,
GC content and secondary-structure features.

**Main problem.** The screening pipeline, plus:

1. `submission_[Team].csv` — predicted relative activity per benchmark sequence and cell type, formatted according to submission template
2. A reproducible repository — README.md, environment.yml, fixed seed, and an
   inference script taking submission-formatted CSV (without predictions) and writing the submission format.

**Bonus (optional).** A single-cell-type specialist model trained only on that cell type's MPRA
data, with the same deliverables.

## Submission format

One row per benchmark sequence:

```
guid,sequence,rel_mtubes,rel_tcell,rel_hepa
```

Predictions are **ratios, not logarithms**, and must be **finite and strictly positive** — every
score is computed on their log2.

## Scoring (75 automatic + 15 presentation + up to 9 bonus)

With `y = log2 r`, actives `A_c = {i : y_i,c > 0}`, and `π_c` the active fraction in cell type `c`:

| block                       | points               | metric                                                                                                          |
| --------------------------- | -------------------- | --------------------------------------------------------------------------------------------------------------- |
| 1. IRES prediction accuracy | 21 (7 per cell type) | `7 · clip((AUPRC_c − π_c)/(1 − π_c), 0, 1)`, all sequences ranked by the submitted value                        |
| 2. Activity, rank           | 18 (6 per cell type) | `6 · clip(ρ_c, 0, 1)`, Spearman on true actives                                                                 |
| 3. Activity, magnitude      | 15 (5 per cell type) | `5 · clip((R_hi_c − RMSE_c)/(R_hi_c − R_lo), 0, 1)`, log2 RMSE on true actives                                  |
| 4. Cell-type discrimination | 21                   | `21 · clip(mean ρ_Δ, 0, 1)` over Spearman of Δlog2 across the pairs (mtubes,tcell), (mtubes,hepa), (tcell,hepa) |
| 5. Presentation             | 15                   | 5 min: architecture, validation, explicit limitations and failure modes                                         |

Constants (`Submission/scoring_leaflet.pdf`): `R_lo = 0.1247` (assay floor, 15 % RSD over n=3 replicates in log2 units), and per cell type

| cell type | column | `R_hi` | `κ` |
|---|---|---|---|
| mtubes | `rel_mtubes` | 0.4911 | 0.8518 |
| tcell | `rel_tcell` | 0.6976 | 1.0658 |
| hepa | `rel_hepa` | 0.3858 | 0.6422 |

`R_hi_c` is the log2 RMSE of the constant predictor `ŷ = κ_c` (mean log2 activity of training
actives).

## License / data use

Organizer-provided task description, MPRA training data, benchmark template and scoring leaflet
belong to Yuria-Pharm (YP Biotech) or corresponding rights holders and are used here for the educational purposes only. Check with the organizers before redistributing them.
