# CLAUDE.md

This repository's instructions for agents live in **[AGENTS.md](AGENTS.md)**. Read that file
first; it is the single source of truth and applies equally to Claude Code and to any other
agent working here.

Accumulated project context — the case brief, scoring breakdown, EDA findings, architecture
research and mentor answers — lives in **[harness/](harness/)**. Read
[harness/README.md](harness/README.md) for what is where.

Two things that are easy to get wrong and expensive to fix, repeated here so they are seen
even if nothing else is:

- **Push only to `origin`** (the team's fork). `upstream` is the organizers' repository.
- **At inference there are only `guid` and `sequence`.** No taxonomy, no cluster. Features
  must be derivable from the sequence alone.
