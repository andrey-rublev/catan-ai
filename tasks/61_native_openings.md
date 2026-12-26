# Task: native_openings, compile the opening forecasts

Read `AGENTS.md`, `docs/native_rollout.md`, `docs/openings.md` and `docs/opening_values.md`. You own `catan/rl/native.py`, `catan/rl/native_rollout.c`,
`catan/rl/forecast.py`, `catan/rl/draft.py`, `tests/native_openings/` and `docs/native_openings.md`. Do not edit `web/`, `catan/server/`, `catan/engine/`,
`catan/bots/`, `checkpoints/` or `tasks/`. Do not contact the PC. **Check first that no release gate runs on the laptop** (a `catan.rl.release_gate`
process): it stops when files under `catan/rl` change. If one runs, work in a separate git worktree and give its path in your summary.

## Why
Opening settlements are now Hard's slowest decisions: about 76 ms, against 47 ms p95 for everything. With the more careful settings of `docs/openings.json` a
single pick took up to 3.9 s with seven games running at once. That makes gates slow, and it limits how many forecasts an opening can afford.
A profile of 6 games gave, of 1.5 s in the setup: network 0.41 s, `draft.opening_scores` 0.31, compiled rollouts called one world at a time 0.19,
`draft.forecast` 0.08, and the rest spread over dealing, copying and packing worlds.

## Build
1. Profile again on at least 5 games, for the installed opening and for `openings.json` with judged ends. Give both tables in the doc.
2. Do the largest items first and stop when the next one is worth under 5%. Likely: `opening_scores` in C, and all worlds of one forecast in one call.
3. **Decisions must stay identical**, including random draws, ties and rounding. Raw scores equal on at least 1,000 setup positions, and whole openings of
   `checkpoints/v11a-turns/hard.npz` equal on at least 200 boards with both settings, with and without the library.
4. The network's floating-point results may not change. Everything must still work, more slowly, without the library.

## Then
Time both settings on one pinned core with one math thread (`OPENBLAS_NUM_THREADS=1`), before and after: mean, p95 and slowest pick. **Start no release gate and
install nothing.**

## Done when
The doc has the profile, timings and test results, `tests/native_openings/` runs in under 30 seconds, and the full suite passes. End with a one-paragraph summary.
