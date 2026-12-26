# Task 59: pick, write and build the next strength improvement

Read `AGENTS.md`, the last 15 Log lines of `tasks/ROADMAP.md`, `docs/hard_values.md`, `docs/more_values.md`, `docs/turn_plans.md`, `docs/deep_turns.md`,
`docs/native_rollout.md`, `docs/weak_spots.md`, `docs/side_moves.md`, `docs/opening_values.md` and `docs/release_gate.md` first.

You own **new files only**: `tools/next59*.py`, `tests/next59/`, `docs/next59.md`, `tasks/60_<name>.md` and `runs/next59/`. Do not edit any existing file,
above all nothing under `catan/`, `checkpoints/`, `tasks/ROADMAP.md`, `web/` or `packaging/`: gates and matches running on both computers bind to that code,
and another agent owns `web/` and `catan/server/`. Subclass or wrap instead. Do not contact the PC. Do not rebuild the compiled library.
Another session may be running a match on this laptop: use at most 4 worker processes at below-normal priority, and one math thread each.

## Current numbers
- Hard AI `v11a-turns`: 27.98% vs 3x v7a-turns, 59.54% vs heuristics. Equal play is 25%.
- Bigger whole-turn budgets help: `huge` 29.08% vs 3x Hard (Expert), `large` 26.15%. `huge` now fits 50 ms and its release gate is running on the PC.
- Missed: values from twice the games 25.08% although their held-out error was clearly lower; robber and discard rollouts 24.92%; opening forecasts judged
  by the values 26.19%; symmetry averaging 25.83%. **Offline gains judged by the values themselves have repeatedly failed to predict matches.**
- A bigger value network and longer training did not help. Play after the opening is worth about four times as much as the opening.

## Step 1: choose, with a cheap probe
Weigh at least three directions that differ in kind from the misses, and explain the choice in `docs/next59.md`. Candidates:
1. Expert iteration: train the policy that shortlists and plays out moves on the choices of the `huge` search, so the same budget sees better plans and
   rollouts follow stronger play.
2. Better use of the budget: allocate rollouts by successive halving with paired deals, and reuse work between the decisions of one turn.
3. Better inference of hidden cards from what opponents did, trades refused and builds not made, used when dealing worlds.
4. Something better that you find in the code or in lost games.
Probe the choice cheaply (under an hour of laptop time). Judge a probe by finished games, never by the value network that chose the moves. If it shows no
room, record that and probe the next direction.

## Step 2: build it
- Write `tasks/60_<name>.md` with the goal, the rule and the seeds **before** measuring strength.
- Build it as an opt-in, resumable tool that runs unattended on the PC (Windows, 32 threads, RTX 3060 12 GB, repo at the same relative path), with a smoke
  mode that finishes in under two minutes here. Give one exact command line, its expected hours and the disk space it needs. It must stop early by itself
  when a fixed check shows it is not learning.
- Match rule: at least 4,800 games against three of the Hard AI named on the command line, bar 26.5% with a 95% Wilson lower bound above 25%, fresh seeds from
  2,650,000,000,000. Take the champion's checkpoint and turn budget as arguments, because `huge` may be installed before this runs.
- Serving time must stay below 50 ms at the 95th percentile for trades and for builds on one pinned laptop core. Estimate it now; the gate measures it.
- Do not start the full run, a release gate or an install. The orchestrator does that.

## Done when
`tests/next59/` passes in under 60 seconds, the full suite passes, the smoke run finished, and `docs/next59.md` gives the choice, the probe with its noise, the
command and what is unverified. End with a one-paragraph summary.
