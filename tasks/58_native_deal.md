# Task: native_deal, compile the rest of the whole-turn search

Read `AGENTS.md`, `docs/native_rollout.md`, `docs/turn_plans.md` and `docs/release_gate.md`. You own `catan/rl/native.py`, `catan/rl/native_rollout.c`,
`catan/rl/turn_plans.py`, `tests/native_rollout/` and `docs/native_rollout.md`. Do not edit `web/`, `catan/server/`,
`catan/engine/`, `catan/bots/`, `checkpoints/` or `tasks/`. Do not contact the PC. **Check first that no release gate is running on the laptop** (a
`catan.rl.release_gate` process): it stops when files under `catan/rl` change. If one is running, work in a separate git worktree, and leave the finished diff
there with its path in your summary.

## Why
Rollouts and the dealing of hidden cards are compiled now. What is left of a decision with the `large` budget is mostly the value network, then listing the turns
(`_reach`) and encoding them for the shortlist, which still run in Python. Every millisecond saved buys a larger budget inside Hard's 50 ms, and larger budgets
have won more games: `deep` needs 51.4 ms and `huge` 60.1.

## Build
1. Profile first, on at least 5 games, and give the table in the doc. Do the largest items first and stop when the next one is worth under 5%.
2. **Decisions must stay identical**, including random draws and ties. Same standard as the existing tests: raw outputs equal on thousands of positions with
   random moves mixed in, and whole decisions of `checkpoints/v11a-turns/hard.npz` equal on at least 2,000 positions with and without the library.
3. Everything must still work, more slowly, without the library.
4. For the network, floating-point results may not change, so stay with NumPy's matrix product. Look for repeated work instead: rows evaluated twice,
   products rebuilt per call, inputs that are zero for a whole batch.

## Then
Run `tools/quick_turns.py` on an idle laptop, unchanged except for a fresh timing seed (from 2,602,000,000,000), and report which budget now fits. **Do not start a
release gate and do not install anything.** The orchestrator decides that.

## Done when
`docs/native_rollout.md` has the new profile, timings and test results. The full suite passes. End with a one-paragraph summary.
