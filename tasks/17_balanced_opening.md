# Task 17 — Balanced opening forecasts

## Goal

Improve initial settlement choices over v3a-search2 on the laptop CPU. Keep the
trained weights and all post-setup decisions fixed. The champion uses ten
short continuations with the same seed schedule for each seat on every board.
An opening can look good just because its numbers are overrepresented.

## Design

Add a default-off `balanced_opening` search option. Start from the champion's
seven draft choices and include up to three additional productive sites,
favoring grain and ore. Finish the draft against the same two kinds of rivals.
Use twelve continuations per table. Within each three-roll block, distribute
all 36 ordered dice pairs across the twelve paths. Pair the dice and deck
across competing sites and keep thefts on a separate stream. Use only the
acting seat's public snapshot and local seeded randomness. Keep the champion's
fourth-main-phase value evaluation and draft prior. Bound the cost by fixing
the shortlist, sample count and horizon.

## Ownership

This brief, `catan/rl/search.py`, `catan/rl/forecast.py`,
`catan/rl/balanced_opening.py`, `tests/next16/`, `tests/balanced_opening/`,
`docs/next16.md`, `docs/balanced_opening.md` and audit data under `docs/`. Use temporary
staging and create `checkpoints/v3a-balanced/` only on success. Leave
existing checkpoints, the engine, v5 training files, runs and tools alone.

## Gate and acceptance

Freeze the candidate before confirmation. Use 600 fresh boards starting at
8,317,000,000 with all four rotations against three v3a-search2 players and
again against three HeuristicBots, trades off. Count draws as non-wins.
Measure non-forced serving calls on one pinned CPU in 20 separate games
starting at 8,317,002,400. Require the per-game 95% Wilson lower bound
above 25% against the champion, at least 46% wins against heuristics and
p95 strictly below 50 ms. Never overwrite a checkpoint. If any check fails,
retain the opt-in experiment, document the result and propose a next idea.

Verify chance coverage, reproducibility, public-information isolation,
compatibility and gate boundaries. Run the full venv pytest suite. Record
counts, intervals, latency including worst case and reproduction steps.
Leave Git commits and pushes to the orchestrator per AGENTS.md.
