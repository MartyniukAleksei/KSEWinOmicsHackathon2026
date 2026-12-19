# harness/

Everything the team learns, in markdown, plus any artifacts worth keeping. This is **our**
work product — organizer-provided data stays in `Data/`, `Task/` and `Submission/`.

The point of this folder: nobody rediscovers what somebody already found out, and an agent
or a teammate starting cold gets up to speed by reading one directory.

## The four blocks

| Folder | What belongs there |
|---|---|
| [`common/`](common/) | Everything cross-cutting: the case brief, task and scoring interpretation, the plan, roles, Definition of Done, mentor answers, open questions, decisions. Start here. |
| [`ml/`](ml/) | Modelling: architecture research, EDA, the CV protocol, feature engineering, the experiment log with CV numbers, what failed and why. |
| [`biology/`](biology/) | IRES mechanism and classes, ITAFs, cell-type biology, interpretation of features in biological terms, the hepatocyte anticorrelation investigation. Feeds the "biological reasoning" the presentation is explicitly judged on. |
| [`presentation/`](presentation/) | The 5-minute deck: outline, script, figures, and `limitations.md` — the running list of limitations and failure modes. |

## What is here now

- `common/01-case-brief.md` — the full brief: biology primer, what we predict, the 75-point
  scoring breakdown, EDA, the hepatocyte finding, baseline, strategy, risks, the 22-hour
  plan, team split, DoD, mentor answers from 19.12. **Living document.**
- `ml/01-architecture-research.md` — four fully specified architecture variants with
  pros/cons, HuggingFace model IDs, frozen-embeddings vs fine-tuning evidence, concrete
  hyperparameters, seven practical traps, six gaps in the published literature.
  ~34 inline citations. **Snapshot, 19.12.**
- `ml/02-experiment-log.md` — every run with both CV protocols and a seed count.
  **Living document.**
- `ml/03-heorhii-scoring-and-experiments.md` — scorer replica, the structure of the
  scoring, the branch experiments, the length investigation. Snapshot, 19.12.
- `biology/01-heorhii-ires-type-tropism.md` — evidence that the hepatocyte
  anticorrelation is IRES class tropism rather than an artifact. Snapshot, 19.12.
- `presentation/limitations.md` — seeded with what we already know. **Living document.**
- `common/02-strategy-19dec-evening.md` — стратегія фінальної ночі: порівняння двох
  комплектів пропозицій, десять ухвалених рішень, розклад на 15.5 год, смуги. **19.12, 18:35.**
- `team/01-lanes-final-night.md` — брифи смуг S1–S5, які можна віддавати виконавцям як є,
  і спільний контракт OOF. **Читати перед тим, як почати працювати.**

`common/01-case-brief.md` was exported from a Claude Doc; one architecture diagram did not
survive the export and shows as a text placeholder. The model inventory table beside it is
intact, so nothing is lost.

## Conventions

- **Name files `NN-topic.md`** inside each block. Personal notes get your name:
  `ml/03-oleksii-kmer-ablation.md`. There is no separate per-person folder on purpose —
  notes are easier to find by topic than by author.
- **Date anything that is a snapshot.** Research goes stale; briefs are maintained.
- **Separate measured from inferred.** Both documents here do this explicitly, and several
  numbers in the research report are estimates rather than citations and are labelled so.
  Keep that discipline — it is also what the judges are looking for.
- **Write down negative results.** What did not work, and why, goes straight into
  `presentation/limitations.md`, which is worth 15 points — as much as the entire hardest
  scoring block.

## Starting from scratch right now

- [Передача: стан на 20.12 ~01:10](team/06-handover-current.md) — чинний базлайн, що в польоті,
  пастки, і перше, що зробити, підхопивши роботу
- [Перевірка CSV локально та в Colab](team/codex-colab.md) — запуск на вигаданих даних і передача результату між агентами.
- [Смуги фінальної ночі](team/01-lanes-final-night.md) — хто чим володіє, контракт, заморожені файли.
- [Бриф S4 · представлення на GPU](team/02-brief-s4-representation.md) — віддається агенту як є; виправляє редакцію, що вказувала фолди в файлі прогнозів.

`AGENTS.md` at the repo root, then the first four sections of `common/01-case-brief.md`.
Ten minutes, and enough to start writing code. Read `ml/01-architecture-research.md` before
choosing a model, not before building the harness.
