# Task 27: pick, write and carry out the next improvement

Read AGENTS.md, tasks/ROADMAP.md, docs/next24.md, docs/rollout_finish.md, docs/next20.md, docs/combined_search.md,
docs/balanced_opening.md, docs/endgame.md and docs/rl_v6.md first.
You run on the laptop (CPU only). Another agent is editing `web/`, `catan/server/`, `packaging/` and `catan/rl/portable.py` in
parallel. Do NOT edit those, or `catan/engine/`, `catan/rl/v5*.py`, `catan/rl/v6*.py` or anything under `runs/` or
`checkpoints/` that you did not create. The PC is training RL v6 (`runs/v6a`) with `catan/rl/v6_search.py`, which mirrors the
serving planners: every existing preset and flag must keep its exact current behaviour, and `tests/rl_v6/` must stay green.
New behaviour goes behind new opt-in settings only.

## Current numbers
- Hard AI champion: `v3a-combined` (v3a-search2 weights + balanced opening + endgame tactics + adaptive rollouts):
  26.79% vs 3x v3a-search2 (643/2400, LB 25.06%), 50.25% vs 3 heuristics, serving p95 33.8 ms (limit 50 ms).
- next24 (rollout_12, win search inside rollouts): 25.42% vs 3x v3a-combined (LB 23.72%), 50.88% vs heuristics, p95 111 ms.
  Not installed. It changed only 4 of 3,738 real choices. A `samples 2` budget reached p95 48.9 ms, strength unmeasured.
- v5a (PC, PPO with trades + style pool, 176 generations): only generation 35 accepted; final confirmation 26.0% vs the
  champion (LB 24.3%), 48% vs the style gauntlet. Not installed. Gates sit at 580-630/2400.
- Balanced opening (task 17) and endgame tactics (task 19) each gave ~26% alone; combined they cleared the gate.

## Step 1: write the brief
Default choice: **realistic rival replies in the opening forecast.** next24 suspects the balanced opening assumes a strong
return site stays free when a champion-level rival would take it. Measure how often that happens, then model rival setup
picks with the champion's own policy (or its top-k) during the opening forecast, within the latency limit.
Pick something else only with clear evidence that it is better (for example a gauntlet weakness you measure). Write it as
`tasks/28_<short_name>.md` (goal, design, files you own, gating, acceptance) before writing any code. Screen on reused screen
seeds, freeze the chosen settings on disk, then confirm once.

## Step 2: carry it out
- Gate against the current champion `v3a-combined`:
  - Fresh seeds starting at 9,200,000,000, all four seat rotations, at least 2400 games.
  - Install it as a new checkpoint (`checkpoints/<name>/best.pt` via a script, never overwriting an existing one) only if its
    95% Wilson lower bound vs 3x v3a-combined is above 25%, it stays >= 46% vs heuristics, and serving p95 is < 50 ms.
- If it does not pass, commit the code behind a flag anyway, report honestly, and name the next idea.
- Tests go in `tests/<short_name>/` and `tests/next27/`. `.venv\Scripts\python.exe -m pytest -q` must pass.
- Write `docs/<short_name>.md` and a short `docs/next27.md` (decision, numbers, next idea).
