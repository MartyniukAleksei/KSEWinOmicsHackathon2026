# presentation/

The 5-minute defence. **15 points** — the same as the entire magnitude block, and far
easier to earn.

The brief names exactly what is judged: **architecture, validation metrics, an explicit
list of limitations, and failure modes**, assessed on clarity and biological reasoning.
Four things, so four parts of the talk. There is no 5-page report — that requirement was
in the old PDF only.

**Belongs here:** slide outline, the spoken script, figures and diagrams, rehearsal notes,
and `limitations.md`.

## Contents

- [Context and decisions (UA)](01-context.md) — jury requirements, design, published results and source notes.
- [Slide text and timing (UA)](02-slide-text.md) — eight slides with review notes.
- [Presentation (offline HTML)](IRES-review.html) — download and open in a browser.
- `limitations.md` — the running list. Living document.

## How to use the time

Five minutes is roughly 650 words. A workable split:

| Part | Time | What it must contain |
|---|---|---|
| The problem and what we predict | 45 s | One sentence of biology, one of the metric |
| Architecture | 90 s | The diagram, and *why* each piece exists |
| Validation | 90 s | Both CV protocols, mean ± std, and the baseline it beats |
| Limitations and failure modes | 75 s | The explicit list — see `limitations.md` |

## Two things that separate a good defence from a demo

**Say what you did not know.** Several questions here genuinely have no published answer:
no deep-learning model for continuous IRES activity exists, no cell-type-specific IRES
model exists, and the hepatocyte anticorrelation we built around is undocumented. Naming
those is stronger than implying we solved a solved problem.

**Give the honest ceiling.** The published state of the art for continuous IRES activity
regression is Spearman ≈ 0.30 (Gritsenko 2017). A team that reports 0.25 and says where
the ceiling is looks better than one that reports 0.25 and says nothing.

## Build it from hour 16, not hour 21

`limitations.md` is filled in continuously by everyone, from hour 0. At the end it becomes
a slide in fifteen minutes instead of being invented at four in the morning.
