# AGENTS.md

Shared instructions for AI coding agents working in this repository.
Human teammates: read this too — it is the short version of what we know.

## What this is

KSE Winter Omics Hackathon 2026, partner **Yuria-Pharm (YP Biotech)**.
We build an *in silico* screening pipeline that takes an arbitrary RNA sequence and a
target cell type and predicts its **IRES activity relative to a PV IRES reference**.

Deadline: **20.12.2026, ~10:00 EET**.

## The task in ten lines

- **Input at inference: `guid` and `sequence` only.** Nothing else. No taxonomy, no family,
  no cluster id. Anything a model needs must be derivable from the sequence.
- **Output:** `submission_[Team].csv` with `guid,sequence,rel_mtubes,rel_tcell,rel_hepa`.
- Predictions are **ratios, not logarithms**, and must be **finite and strictly positive**.
  Every score is computed on their `log2`. A zero, a negative or a NaN breaks scoring.
- Training data: `Data/WinOmicsHack_YP_IRES_train.tsv`, 1686 sequences, 300–1000 nt, ACGT.
- Benchmark: 430 sequences, labels withheld, same experiment, **several IRES types**.
- Scoring, 75 automatic points: see `harness/common/01-case-brief.md` for the full breakdown.
  Blocks 1, 2 and 4 are **purely rank-based**; only block 3 depends on absolute values.

## Hard rules — do not violate these

1. **Never push to `upstream`.** `upstream` is the organizers' repo (`YP-Biotech/...`).
   Push only to `origin` (`MartyniukAleksei/...`). Prefer `git push origin main` explicitly.
2. **Never modify `Data/`, `Task/` or `Submission/submission_template.csv`.** They are
   organizer-provided inputs. Write derived data to `harness/` or a new `work/` folder.
3. **Cell type is a parameter, not a hard-coded trio.** Keep the list of cell types in one
   config value; build heads in a loop over it; never write a function that assumes exactly
   three columns. The bonus task may introduce a fourth cell type (unconfirmed — see
   `harness/common/01-case-brief.md`), and retrofitting this late is expensive.
4. **Cross-validation is grouped, always.** Use `GroupKFold` on `cluster` *and* a second,
   stricter protocol grouped by taxonomic `family`, with Picornaviridae as its own
   leave-one-family-out fold. Report both numbers. A random split is not acceptable evidence.
5. **No leakage from training-only columns.** `family`, `taxonomy`, `organism` and `cluster`
   exist in the training file but not at inference. They may be used as auxiliary targets or
   for CV stratification, never as model inputs.
6. **Every reported number comes with its CV protocol and seed.** A single-seed number on
   1686 examples is not evidence; report mean ± std across seeds.
7. **Fixed seed everywhere.** Deliverable requires it.

## Key numbers, so nobody re-derives them

| | mtubes | tcell | hepa |
|---|---|---|---|
| Active fraction π | 12.3% | 17.8% | 56.0% |
| Mean log2 of actives (κ) | 0.8518 | 1.0658 | 0.6422 |
| `R_hi` (block 3 zero point) | 0.4911 | 0.6976 | 0.3858 |

`R_lo = 0.1247` for all cell types.

Spearman between cell types: mtubes↔tcell **+0.74**, mtubes↔hepa **−0.36**, tcell↔hepa **−0.38**.
The hepatocyte anticorrelation is the dominant structure in the data and drives block 4.

Baseline to beat: ridge on k-mer frequencies, 5-fold GroupKFold by cluster → **20.9 / 75**
(block 1: 8.4, block 2: 2.2, block 3: 0.0, block 4: 10.3).

Caution: 1686 sequences in 1522 clusters is **1.11 sequences per cluster**, so clustering
barely groups anything. This is why rule 4 asks for the family-level protocol too.

## Repository layout

```
Data/                 organizer-provided MPRA training set — read-only
Task/                 organizer-provided task description — read-only
Submission/           template and scoring leaflet — read-only
Extension datasets/   bulk RNA-seq per cell type (optional descriptors)
harness/              our accumulated context, in four blocks
harness/common/       case brief, scoring, plan, roles, mentor answers
harness/ml/           architecture research, EDA, CV protocol, experiment log
harness/biology/      IRES mechanism, ITAFs, cell-type biology
harness/presentation/ deck outline, figures, limitations.md
```

## Deliverables

1. `submission_[Team].csv`
2. Reproducible repository: `README.md`, `environment.yml`, fixed seed, and an inference
   script taking a submission-formatted CSV without predictions and writing the full format.
   **Weights ship with the code** — the script must work on unseen sequences, so neither a
   prediction cache nor an embedding cache substitutes for a model.
3. A 5-minute presentation: architecture, validation metrics, explicit limitations and
   failure modes. There is **no** 5-page report; that requirement was in the old PDF only.

Optional bonus: a single-cell-type specialist model, same deliverables, up to 9 points.

## Conventions for agents

- Write new code under `src/`, experiments under `work/`, never into `Data/` or `Task/`.
- Before claiming an improvement, run both CV protocols and paste both numbers.
- Append anything you learn that the team should not have to rediscover to
  the matching `harness/` block as `NN-<your-name>-<topic>.md`, rather than only
  reporting it in chat. See `harness/README.md` for which block is which.
- Keep appending to `harness/presentation/limitations.md`; it feeds the presentation
  directly and is worth as many points as the entire block 3.
- Validate any CSV you produce: row count, guid match, all values finite and `> 0`.
- For the synthetic CSV smoke test and Colab handoff, see [harness/team/codex-colab.md](harness/team/codex-colab.md).
