# Task 35: pick, write and carry out the next improvement

Read AGENTS.md, tasks/ROADMAP.md, docs/next32.md, docs/robber_pressure.md, docs/next30.md, docs/distilled_rival.md,
docs/next27.md, docs/rival_opening.md, docs/next24.md, docs/rollout_finish.md, docs/next20.md, docs/combined_search.md,
docs/endgame.md and docs/rl_v6.md first.
You run on the laptop (CPU only). Do NOT edit `web/`, `catan/server/`, `packaging/`, `catan/engine/`, `catan/bots/`,
`catan/rl/portable.py`, `catan/rl/v5*.py`, `catan/rl/v6*.py`, or anything under `runs/` or `checkpoints/` that you did not
create. The PC is training RL v6 (`runs/v6a`) with `catan/rl/v6_search.py`, which mirrors the serving planners, and the play
app serves the champion through `catan/rl/portable.py`: every existing preset and flag must keep its exact current
behaviour, and `tests/rl_v6/`, `tests/portable_app/`, `tests/game_feel/` and `tests/access_mobile/` must stay green. New
behaviour goes behind new opt-in settings only.

## Current numbers
- Hard AI champion: `v3a-combined` (v3a-search2 weights + balanced opening + endgame tactics + adaptive rollouts):
  26.79% vs 3x v3a-search2 (643/2400, LB 25.06%), 50.25% vs 3 heuristics, serving p95 33.8 ms (limit 50 ms).
- Five single serving-rule changes in a row missed the gate against v3a-combined (642 wins of 2400 needed):
  robber tile rule 627 (26.13%, +122/-95 on matched boards), rival_blend 637 (26.54%), distilled_blend 599,
  rollout_12 25.42%, balanced-opening variants. Each hand-written rule moves only a few dozen games.
- PC v6a (expert iteration + VP-margin head) is at generation 86 with only 2 accepted generations (7 and 18); later gates
  win 571-608/2400 against its champion. It is not your concern.

## Step 1: write the brief
Hand-written rules have plateaued, so change the approach. Default choice: **tune the serving search's numeric knobs
jointly instead of adding another rule.** List every numeric setting the v3a-combined planner uses (exploration constant,
simulations or time budget, prior temperature, value vs VP-margin/rollout blend weights, rollout depth and count, endgame
and opening thresholds, robber/rival flags as on/off dimensions). Run a cheap noisy optimiser (SPSA, CMA-ES or successive
halving over a Latin-hypercube sample) against 3x v3a-combined on reused screen seeds, with the 50 ms p95 budget as a hard
constraint, and keep the paired-board design so each candidate is compared on identical deals. Include the combinations of
the near-miss flags (robber tile + rival_blend, robber tile + rival_blend + rollout_12 if it fits the budget) as candidates.
If the knobs turn out to be already near-optimal (no candidate beats the champion by 2 points on screen), say so and fall
back to the best near-miss combination.
Write it as `tasks/36_<short_name>.md` (goal, knob list with current values, optimiser, budget, files you own, gating,
acceptance) before writing tuning code. Screen on reused screen seeds, freeze the chosen settings on disk, then confirm once.
Keep total compute reasonable: budget about 6 hours of laptop CPU for the search, then confirm.

## Step 2: carry it out
- Gate against the current champion `v3a-combined`:
  - Fresh seeds starting at 9,600,000,000, all four seat rotations, at least 2400 games.
  - Install it as a new checkpoint (`checkpoints/<name>/best.pt` via a script, never overwriting an existing one) only if its
    95% Wilson lower bound vs 3x v3a-combined is above 25%, it stays >= 46% vs heuristics, serving p95 is < 50 ms and
    first-pick p95 is under 600 ms.
- If it does not pass, commit the code behind a flag anyway, report honestly, and name the next idea.
- Tests go in `tests/<short_name>/` and `tests/next35/`. `.venv\Scripts\python.exe -m pytest -q` must pass.
- Write `docs/<short_name>.md` (include the knob table, the optimiser trace and the final settings) and a short
  `docs/next35.md` (decision, numbers, next idea).
