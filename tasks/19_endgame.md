# Task 19 — Endgame tactics

## Goal

Convert wins the champion misses in the last few actions of a turn. On
8,316,002,004, turn 50, seat 1 can win with two roads and a bank trade.
Also defend against an opponent close to winning when we cannot finish.

## Design

Add an opt-in `SearchConfig(endgame=True)` to the v3a-search2 forecast
preset. Before policy pruning or the free-road shortcut, search a bounded
number of legal same-turn continuations from the acting player's public
view. Check the engine's winner, including both awards. Cover builds,
harbor and bank trades, and playable development cards. Never rely on a
sampled draw, roll, or theft for a guaranteed win. Prefer short lines and
recompute after each decision. Keep the champion's search as fallback.

Separately consider robber targets near victory, settlements that split a
leader's road and contested edges that would give a rival the road award.
Treat threats as estimates based on public evidence. Keep all changes off
by default and leave opening play and weights alone.

## Ownership

Own this brief, `catan/rl/search.py`, new endgame modules in `catan/rl/`,
shared audit helpers in `catan/rl/balanced_opening.py` if needed,
`tests/next18/`, `tests/endgame/`, `docs/endgame.md`, `docs/endgame.json` and
`docs/next18.md`. Only a passing candidate may create
`checkpoints/v3a-endgame/`. Leave the engine, v5 files, tools, runs,
existing checkpoints and PC alone. The orchestrator handles Git.

## Gate and acceptance

Use the laptop CPU, no player trades, 600 fresh boards starting at
8,319,000,000 and each of four candidate seats per board against each
field. Count draws as non-wins. Require all three checks before publication.

* Against three v3a-search2 bots, the two-sided 95% Wilson lower bound
  must exceed 25% (at least 642 wins in 2,400).
* Against three HeuristicBots, win at least 46% (1,104 in 2,400).
* After workers exit, time non-forced serving choices on one pinned CPU
  over 20 more games from 8,319,002,400. Require p95 below 50 ms.

Test the missed finish, awards, chance boundaries, defense, flag isolation
and audit safeguards. Run `.venv\Scripts\python.exe -m pytest -q`. Report
counts, intervals, latency, decision, limitations and the next experiment.
Retain a failed candidate behind its flag without publishing it.
