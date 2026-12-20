# KSE Winter Omics Hackathon 2026 — Finding New IRES Elements for Circular RNA

Partner: **Yuria-Pharm (YP Biotech)**

This repository holds the task description and the dataset for the KSE Winter Omics Hackathon 2026 challenge: design of  *in silico* screening pipeline that takes an arbitrary RNA sequence and a target cell type and predicts
the sequence's activity as an **IRES** (internal ribosome entry site), expressed **relative to a
PV IRES reference variant**, at a scale usable for metagenomic screening.

## Our solution — Team StayHard

Everything below this section is the organizers' task description. This section is ours.

**Architecture.** One model per cell type, each a three-stage LightGBM composition
(regressor on all sequences, activity classifier, regressor on actives only) over 2,117
features derived from the sequence alone: global and 5'/3'-local k-mer frequencies,
mechanism-backed motifs, composition, and ViennaRNA partition-function structure
descriptors. Three branches — the LightGBM composition, a ranking objective and a
cross-cell Δlog2 model — are z-scored per column and averaged with fixed equal weights,
then mapped from log2 to ratios through a shared calibration `s = 0.29`, derived as
`rho · R_hi` for this exact ensemble. Cell types are a config value, never a hard-coded
trio. Nothing taxonomic enters the model: `family`, `organism` and `cluster` exist only in
training and are used for grouped cross-validation, never as inputs.

**Validation.** Two grouped protocols, always both: `GroupKFold` on sequence-identity
clusters, and a stricter family-level split with Picornaviridae held out as its own fold.
Every number is a mean ± std over five fixed seeds. Early stopping watches an inner split
of the training fold, not the held-out fold — the leaky variant read 1.1–1.8 points higher.
Numbers, including what failed, are in
[`harness/ml/02-experiment-log.md`](harness/ml/02-experiment-log.md); limitations and
failure modes in
[`harness/presentation/limitations.md`](harness/presentation/limitations.md).

**Reproducing it.** Weights ship in `artifacts/`; nothing has to be retrained. Seed 42,
fixed in `src/config.py`. The configuration is frozen — inference does not choose a model
at run time, so this repository predicts the same thing here and on your machine.

```bash
conda env create -f environment.yml          # or see SOLUTION.md for uv
python src/predict.py benchmark.csv submission_StayHard.csv
python src/predict_bonus.py --cell hepa benchmark.csv bonus_StayHard.csv
python src/predict.py --self-test            # synthetic rows, determinism check
```

[`SOLUTION.md`](SOLUTION.md) — the code, how to run each stage, and the three rules that
are easy to break. [`BONUS.md`](BONUS.md) — the hepatocyte specialist.

---

## Repository contents

```
Task/        Winter Omics Hackathon — IRES for circRNA CellTypes-UpdatedScoring.docx
Data/        WinOmicsHack_YP_IRES_train.tsv      MPRA training set (organizer-provided)
Submission/  submission_template.csv             empty submission template
             scoring_leaflet.pdf                 exact scoring formulas and constants
Extension datasets/
  extension_rnaseq/                              bulk RNA-seq profiles of the three cell types

src/         the pipeline; predict.py is the entry point for the main task
artifacts/   shipped weights (final/ main model, bonus/ hepa specialist) and OOF matrices
SOLUTION.md  what the code does and how to run it
BONUS.md     the bonus deliverable: hepa specialist, both protocols, limitations
harness/     accumulated context: case brief, biology, experiment log, limitations
```

**Where the measurement history lives.** Every hypothesis anyone on the team tested, with
its score under both CV protocols, is in
[`harness/ml/02-experiment-log.md`](harness/ml/02-experiment-log.md) — newest first, one
block per run, including the ones that failed. The out-of-fold prediction matrices behind
those numbers are tracked in `artifacts/oof_*.npy`, so any figure in the log can be
recomputed without refitting. Start there before repeating an experiment.

## Team workflow

See [Colab MCP and CSV checks](harness/team/codex-colab.md) for Codex setup, a repeatable cloud smoke test, and how to hand off the result.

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


### Extension dataset — `Extension datasets/extension_rnaseq/`

Bulk RNA-seq baseline profiles for the three cell types, as a source of cell-type descriptors.
**Optional**: it changes nothing about the task, the benchmark or the scoring.

| cell type    | submission column | GEO series | samples | material                                                       |
| ------------ | ----------------- | ---------- | ------- | -------------------------------------------------------------- |
| myotubes     | `rel_mtubes`      | GSE81965   | 5       | donor muscle precursor cells differentiated in vitro, 0 h       |
| hepatocytes  | `rel_hepa`        | GSE146023  | 3       | cryopreserved primary human hepatocytes, day 4 in culture       |
| CD8+ T cells | `rel_tcell`       | GSE245739  | 5       | primary CD8+ T cells, 5 donors, control construct, unstimulated |

13 samples over 39,376 genes. These are NCBI's uniformly computed GEO counts — one pipeline,
one reference, one set of row identifiers — so the three matrices concatenate directly. Rows
are Entrez GeneIDs, columns are GSM accessions.

Files: per-cell-type count matrices, `counts_all_celltypes.tsv` (all 13 samples),
`sample_metadata.tsv`, `gene_info.tsv` (GeneID to symbol) and `README_extension_rnaseq.md`,
which covers the caveats. In short: the counts are **raw** — normalise (CPM, TMM, DESeq2 size
factors) before comparing anything, as sequencing depth differs between the series — the
purpose is **qualitative** (which genes are on in each cell type), not a calibrated measure of
expression differences, and the gene symbols are a convenience mapping, not authoritative.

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
