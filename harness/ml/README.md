# ml/

Everything about modelling: what we tried, what it scored, and why.

**Belongs here:** architecture research, EDA, the cross-validation protocol, feature
engineering notes, the experiment log, hyperparameter findings, failures and their causes,
runtime and memory measurements.

**Does not belong here:** the biological reasoning behind a feature (`biology/`), or the
slide that explains the architecture (`presentation/`).

## Contents

- `01-architecture-research.md` — literature review of candidate architectures, four
  specified variants with pros/cons, HuggingFace model IDs, hyperparameter recipes, traps.
  Snapshot of 19.12; the estimates in it are labelled as estimates, not citations.
- `02-experiment-log.md` — every run, newest first, in the format below. **Living.**
- `03-heorhii-scoring-and-experiments.md` — the scorer replica and why it is trustworthy,
  the two structural facts about the scoring (only block 3 sees absolute values; blocks 2
  and 3 are one quantity), branches A and G and the blend, and the length investigation.
  Also three model-id corrections that the research snapshot does not list.

## The rule for every number posted here

A result is **two numbers and a seed count**, never one: the score under `GroupKFold` on
`cluster`, and the score under the stricter protocol grouped by taxonomic `family` with
Picornaviridae as its own leave-one-family-out fold. With 1.11 sequences per cluster the
first protocol is close to a random split and will flatter you.

Report mean ± std across seeds. On 1686 examples a single-seed number is not evidence —
in the benchmarks we reviewed, seed variance was as large as the effect of changing model.

## Experiment log format

Append to `02-experiment-log.md`, newest first, one short block per run:

```
## 2026-12-19 21:40 — frozen RNA-FM + ridge, mean-pooled last layer
cluster-CV:  B1 11.2  B2 4.1  B3 0.4  B4 13.0  total 28.7  (5 seeds, ±0.6)
family-CV:   B1  9.8  B2 3.4  B3 0.2  B4 11.1  total 24.5  (5 seeds, ±1.1)
what changed: baseline + embeddings
verdict: keep
```
