# Task: turn_plans (Claude until Codex resets, then Astra)

Read `docs/weak_spots.md`, `docs/rl_v7.md` (search budget), `docs/endgame.md`, `docs/rl_v8.md` and `docs/rollout_finish.md` first.

## Why
- Later play supplies about 20 points of the edge over HeuristicBot, the opening about 5.
- More samples alone look unpromising: doubling them left 97.6% of choices unchanged in the v7 audit.
- A larger network looked only slightly better offline (`docs/rl_v7.md`), at about twice the cost per pass.
- The planner scores the policy's top 3 **single actions** plus the heuristic choice, then lets heuristic rollouts finish the turn.
  A good multi-step turn (bank trade, then build, then buy) can be missed or be finished badly.

This last point is a hypothesis. Test it before building anything large.

## Step 1: headroom probe (stop here if it fails)
On about 1,000 main-phase positions from fresh Hard self-play games, trades on, list whole-turn plans of up to 4 actions
(bank and harbour trades, builds, development cards), without duplicates that reach the same position. Score the best plans
and the champion's actual turn on the **same** sampled worlds and dice, then rescore the winner on fresh worlds to remove selection bias.
Report how often a plan is reliably better and by how much. Use public information only. Continue only if the
rescored average gain per game is clearly above zero.

## Step 2: build and gate
- Add an opt-in search setting, off by default, with existing checkpoints unchanged. Mean and p95 per decision within the release gate limits.
- Tests: legality, determinism, no hidden information, old settings identical.
- Tune on screening seeds, freeze, then run `catan.rl.release_gate` rules on fresh seeds against the current Hard AI. The gate currently accepts
  weights or v8 settings, so extend it if needed. Install only on a pass, then rebuild the Windows app and run `packaging/play_check.py`.
- Do not deploy to the PC while v8a, its gate or v9a is running.
- Write `docs/turn_plans.md` whatever the result.
