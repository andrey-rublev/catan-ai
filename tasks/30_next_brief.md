# Task 30: pick, write and carry out the next improvement

Read AGENTS.md, tasks/ROADMAP.md, docs/next27.md, docs/rival_opening.md, docs/next24.md, docs/rollout_finish.md,
docs/next20.md, docs/combined_search.md, docs/balanced_opening.md, docs/endgame.md and docs/rl_v6.md first.
You run on the laptop (CPU only). Another agent is editing `web/`, `catan/server/` and `packaging/` in parallel. Do NOT edit
those, or `catan/engine/`, `catan/bots/`, `catan/rl/portable.py`, `catan/rl/v5*.py`, `catan/rl/v6*.py`, or anything under
`runs/` or `checkpoints/` that you did not create. The PC is training RL v6 (`runs/v6a`) with `catan/rl/v6_search.py`, which
mirrors the serving planners, and the play app serves the champion through `catan/rl/portable.py`: every existing preset and
flag must keep its exact current behaviour, and `tests/rl_v6/` and `tests/portable_app/` must stay green. New behaviour goes
behind new opt-in settings only.

## Current numbers
- Hard AI champion: `v3a-combined` (v3a-search2 weights + balanced opening + endgame tactics + adaptive rollouts):
  26.79% vs 3x v3a-search2 (643/2400, LB 25.06%), 50.25% vs 3 heuristics, serving p95 33.8 ms (limit 50 ms).
- next27 (`rival_blend`, champion-policy rival replies in the opening forecast): 637/2400 = 26.54% vs 3x v3a-combined
  (LB 24.81%, needed 642), 49.33% vs heuristics, p95 29.07 ms, but first-pick p95 rose 294 -> 1,099 ms. It changed 513 of
  1,800 first picks for a net +37 wins. Not installed. next27 suggests distilling the champion's setup replies into a cheap
  rival policy and keeping the draft planner for our own return.
- next24 (rollout_12): 25.42% vs 3x v3a-combined (LB 23.72%), p95 111 ms. Not installed.
- Earlier near-misses vs the champion of the day: balanced opening 25.9%, endgame tactics 26.0%; combined they cleared the gate.
- PC v6a (expert iteration + VP-margin head) is at about generation 21 with 2 accepted generations; it is not your concern.

## Step 1: write the brief
Default choice: **cheap distilled rival setup policy.** Fit a small numpy model (or table) that predicts the champion's
setup picks from cheap features, check its top-1/top-3 agreement on held-out setups, and use it for rival replies in the
opening forecast so first-pick latency returns near the champion's while keeping (or improving) the +37-win effect. Then
screen whether combining it with the other flagged near-misses adds up, as balanced opening + endgame did.
Pick something else only with clear evidence that it is better (for example a weakness you measure in the champion's losses).
Write it as `tasks/31_<short_name>.md` (goal, design, files you own, gating, acceptance) before writing any code. Screen on
reused screen seeds, freeze the chosen settings on disk, then confirm once.

## Step 2: carry it out
- Gate against the current champion `v3a-combined`:
  - Fresh seeds starting at 9,300,000,000, all four seat rotations, at least 2400 games.
  - Install it as a new checkpoint (`checkpoints/<name>/best.pt` via a script, never overwriting an existing one) only if its
    95% Wilson lower bound vs 3x v3a-combined is above 25%, it stays >= 46% vs heuristics, serving p95 is < 50 ms and
    first-pick p95 is under 600 ms.
- If it does not pass, commit the code behind a flag anyway, report honestly, and name the next idea.
- Tests go in `tests/<short_name>/` and `tests/next30/`. `.venv\Scripts\python.exe -m pytest -q` must pass.
- Write `docs/<short_name>.md` and a short `docs/next30.md` (decision, numbers, next idea).
