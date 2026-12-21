# Task 32: pick, write and carry out the next improvement

Read AGENTS.md, tasks/ROADMAP.md, docs/next30.md, docs/distilled_rival.md, docs/next27.md, docs/rival_opening.md,
docs/next24.md, docs/rollout_finish.md, docs/next20.md, docs/combined_search.md, docs/endgame.md and docs/rl_v6.md first.
You run on the laptop (CPU only). Do NOT edit `web/`, `catan/server/`, `packaging/`, `catan/engine/`, `catan/bots/`,
`catan/rl/portable.py`, `catan/rl/v5*.py`, `catan/rl/v6*.py`, or anything under `runs/` or `checkpoints/` that you did not
create. The PC is training RL v6 (`runs/v6a`) with `catan/rl/v6_search.py`, which mirrors the serving planners, and the play
app serves the champion through `catan/rl/portable.py`: every existing preset and flag must keep its exact current
behaviour, and `tests/rl_v6/`, `tests/portable_app/` and `tests/game_feel/` must stay green. New behaviour goes behind new
opt-in settings only.

## Current numbers
- Hard AI champion: `v3a-combined` (v3a-search2 weights + balanced opening + endgame tactics + adaptive rollouts):
  26.79% vs 3x v3a-search2 (643/2400, LB 25.06%), 50.25% vs 3 heuristics, serving p95 33.8 ms (limit 50 ms).
- Opening-forecast changes have now missed the gate four times in a row against the champion of the day:
  distilled_blend 24.96% (599/2400, LB 23.27%), rival_blend 26.54% (LB 24.81%, 5 wins short), balanced opening 25.9%,
  rollout_12 25.42%. In next30 the blend changed 476 first picks for +81/-82 wins: the opening looks close to saturated.
- PC v6a (expert iteration + VP-margin head) is at about generation 43 with 2 accepted generations; it is not your concern.

## Step 1: write the brief
This is a plateau on the opening, so change the approach. Default choice: **measure, then fix, the champion's biggest
mid/late-game weakness.** Play at least 1200 games of v3a-combined vs 3x v3a-combined and vs 3 heuristics on screen seeds
and log where the losing seats fall behind: robber placement and steal targets, development-card timing (knights held too
long, monopoly/year-of-plenty use), bank/port trade choices, road racing for longest road, city-vs-settlement timing, and
turns lost while blocked. Rank the weaknesses by estimated wins at stake, pick the largest one that a cheap serving-time
rule or small search tweak can fix within the 50 ms p95 budget, and screen it. If two fixes each help a little, screen them
combined, as balanced opening + endgame did. Pick next30's suggestion (training on Task 28's per-finalist score changes)
only if your loss analysis shows the opening still holds the largest share of losses.
Write it as `tasks/33_<short_name>.md` (goal, measured evidence, design, files you own, gating, acceptance) before writing
fix code. Screen on reused screen seeds, freeze the chosen settings on disk, then confirm once.

## Step 2: carry it out
- Gate against the current champion `v3a-combined`:
  - Fresh seeds starting at 9,500,000,000, all four seat rotations, at least 2400 games.
  - Install it as a new checkpoint (`checkpoints/<name>/best.pt` via a script, never overwriting an existing one) only if its
    95% Wilson lower bound vs 3x v3a-combined is above 25%, it stays >= 46% vs heuristics, serving p95 is < 50 ms and
    first-pick p95 is under 600 ms.
- If it does not pass, commit the code behind a flag anyway, report honestly, and name the next idea.
- Tests go in `tests/<short_name>/` and `tests/next32/`. `.venv\Scripts\python.exe -m pytest -q` must pass.
- Write `docs/<short_name>.md` (include the loss-analysis table) and a short `docs/next32.md` (decision, numbers, next idea).
