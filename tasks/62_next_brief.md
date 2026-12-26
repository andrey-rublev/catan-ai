# Task 62 (name `next62`): prepare the next PC run

Read `AGENTS.md`, the open items and the last 15 Log lines of `tasks/ROADMAP.md`, `docs/hard_values.md`, `docs/more_values.md`, `docs/value_probe.md`,
`docs/value_gaps.md`, `docs/side_moves.md`, `docs/opening_values.md`, `docs/native_rollout.md`, `docs/next59.md` and `docs/rl_v10.md`.

The PC (28 workers, one GPU) tunes the Hard AI's settings until about 2026-12-27 04:30. It then needs a new idea, built and tested here first.
**Do not contact the PC.** Claude deploys and starts the run.

## Current numbers
- Hard AI: `checkpoints/v11a-both/` (policy network, separate value network, whole-turn search on the `deep` budget, careful openings judged by the value
  network). Release gate: 1323/4800 = 27.56% vs 3x v11a-turns, 62.75% vs three heuristics.
- What worked: whole-turn plans, values learned from games finished by Hard AIs, and larger budgets together with judged openings.
- What missed since: twice as many games for the same value recipe (25.08%), four times the rollouts (25.62%), close endgames played out (24.92%), rollouts for
  robber and discards (24.92%), and seeing rivals' resource hands (26.58%, upper bound of card counting).
- Offline gains judged by the values themselves have repeatedly failed to predict a match. Do not choose anything by them alone.

## Step 1: write the brief
Pick **one** idea for a PC run of at most 24 hours that is different in kind from the misses above, and say why the evidence favours it. Candidates:
- values or a policy learned from games of **today's** Hard AI for positions the value network never saw, such as the end of the opening
- a policy for whole turns, or for trades, learned from real game results instead of from search values
- population play: a second, differently trained strong player as opponent, so that improvements are not only against copies of itself

Write it as `tasks/63_<short_name>.md` before any code: goal, evidence, design, files, seeds, cost estimate on the PC, and a rule fixed in advance that says when
the run stops early and when it goes to the release gate.

## Step 2: build it
- A resumable runner with one command, atomic saves, an early check that ends a hopeless run within 6 hours, and `summary.json` at the end.
- Its deciding match is one candidate against three v11a-both, with player trades, on fresh boards x 4 seats, at least 2,400 games, from seed
  2,700,000,000,000. No seed used elsewhere in the repository.
- A smoke mode that runs every stage in under two minutes and never reports a pass.

## Limits
- You own only new files: `catan/rl/next63*.py`, `tools/next63*.py`, `tests/next63/`, `docs/next63.md` and `tasks/63_*.md`. Do not edit any existing file.
  Other sessions edit `catan/table/`, `catan/server/` and `web/`, and Claude runs `tools/expert_gap.py`.
- **A match occupies the laptop's processor. Use at most one worker process of your own**, apart from the smoke and test runs, with one math thread
  (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`). Long measurements belong in the PC run. Label laptop timings as taken under load.
- Do not rebuild the compiled library, install a checkpoint, commit or push.

## Done when
The smoke run, a repeated smoke run that resumes, and `tests/next63/` pass, and the full suite has been run. `docs/next63.md` gives the exact PC command, the disk
space and hours it needs, and what stays unverified. End with a one-paragraph summary.
