# Task 21 — Combined search on the laptop

## Goal

Test whether balanced settlement forecasts and bounded same-turn wins
together can beat v3a-search2 with unchanged weights. Keep all changes
opt-in and use the public snapshot only.

## Design and selection

Use six CPU workers, one thread each, no player trades. Screen the following
presets in order against three v3a-search2 bots on the same 80 boards
starting at 8,921,000,000, playing each seat once per board (320 games).

1. Combine the two existing flags at their original settings.
2. Halve the draft score weight from 0.008 to 0.004 in the balanced forecast.
3. Keep the original opening weight and disable defensive overrides while
   retaining the four-action finish search. Task 19 found little room to
   improve theft targeting.
4. Apply both changes together.
5. Add the inexpensive adaptive rollout from search v2 to the original
   combination. Start with three paired worlds and continue to ten for
   close contenders within 0.045 of the leader.

Select by most champion wins, breaking ties in list order. Record all counts,
the source digest and the winning settings on disk before confirmation.
Screen results are exploratory. Confirm only the selected preset once and
do not reselect on confirmation outcomes.

## Scope

Own this brief, catan/rl/{search,forecast,endgame,combined_search}.py,
tests/combined_search/, tests/next20/, docs/combined_search*.json,
docs/combined_search.md and docs/next20.md. Use new temporary files only.
The only installation target is a new checkpoints/v3a-combined/ directory.
Leave existing checkpoints, training, engine, tools, server and web alone.

## Gate and acceptance

Play both fields on 600 fresh boards starting at 9,000,000,000, rotating
through all four seats (2,400 games per field). Count draws as non-wins.
Require the two-sided 95% Wilson lower endpoint above 25% against three
champions and at least 46% wins against three heuristics. After workers
exit, require p95 below 50 ms across non-forced serving calls in 20 games
on one pinned CPU from 9,000,002,400. Use the existing serving protocol.

Only publish by script if every gate passes, the source is unchanged and
the destination is new. Verify weights and search settings after reload.
Otherwise retain the opt-in code and current champion. Run the full pytest
suite via the repo venv. Report the screen, confirmation, decision,
limitations, reproduction commands and a next experiment. Leave commits
to the orchestrator per AGENTS.md.
