# harness/

Accumulated context for the team and for AI agents. Everything here is **our** work product,
not organizer-provided data. The point of the folder is that nobody has to rediscover what
somebody else already found out, and that an agent starting cold can get up to speed by
reading one directory.

## What is here

| File | What it holds | Status |
|---|---|---|
| `01-case-brief.md` | The full case brief: biology primer, what we actually predict, the 75-point scoring breakdown, EDA of the training set, the hepatocyte anticorrelation finding, baseline results, strategy, risks, the 22-hour plan, team split, Definition of Done, questions for the organizers and mentor, and what the mentor answered on 19.12. | Living |
| `02-architecture-research.md` | Literature research into state-of-the-art architectures: four fully specified variants with pros/cons, HuggingFace model IDs, frozen-embeddings vs fine-tuning evidence, concrete hyperparameters, seven practical traps, six genuine gaps in the published literature. ~34 inline citations. | Snapshot, 19.12 |
| `team/` | Individual teammates' artifacts. One file per person per topic. | Open |

`01-case-brief.md` was exported from a Claude Doc. One architecture diagram did not survive
the export and shows as a text placeholder; the diagram is reproducible from the model
inventory table in the same section.

## Conventions

- **Name files `NN-topic.md`** at the top level, `team/<name>-<topic>.md` inside `team/`.
- **Date anything that is a snapshot.** Research and measurements go stale; the brief is
  maintained, the research report is not.
- **Separate what was measured from what was inferred.** Both documents here do this
  explicitly, and it matters: several numbers in the research report are estimates rather
  than citations, and they are labelled as such. Keep that discipline.
- **Write down the negative results too.** What did not work, and the reason, is worth as
  much here as what did — it goes straight into the limitations slide, which carries 15
  points, the same as the entire hardest scoring block.

## Quick orientation for someone starting now

Read, in this order: `AGENTS.md` at the repo root, then the first four sections of
`01-case-brief.md` (what the task actually is, the biology, what we predict, the metrics).
That is about ten minutes and covers everything needed to start writing code. Read
`02-architecture-research.md` before choosing a model, not before writing the harness.
