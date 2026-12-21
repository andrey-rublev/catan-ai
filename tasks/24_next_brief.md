# Task 24: pick, write and carry out the next improvement

Read AGENTS.md, tasks/ROADMAP.md, docs/next20.md, docs/combined_search.md, docs/endgame.md, docs/search_v2.md and docs/rl_v6.md first.
You run on the laptop (CPU only). Another agent is editing `web/` and `catan/server/` in parallel. Do NOT edit those, or
`catan/engine/`, `catan/rl/v5*.py`, `catan/rl/v6*.py` or anything under `runs/` or `checkpoints/` that you did not create.
The PC is about to train RL v6 with `catan/rl/v6_search.py`, which mirrors the serving planners: every existing preset and flag
must keep its exact current behaviour, and `tests/rl_v6/` must stay green. New behaviour goes behind new opt-in settings only.

## Current numbers
- Hard AI champion: `v3a-combined` (v3a-search2 weights + balanced opening + endgame tactics + adaptive rollouts):
  26.79% vs 3x v3a-search2 (643/2400, LB 25.06%), 50.25% vs 3 heuristics, serving p95 33.8 ms (limit 50 ms).
- Previous champion `v3a-search2`: 30.0% vs 3x v3a-plus, 48.5% vs heuristics.
- v5a (PC, PPO with trades + style pool) accepted only generation 35 of ~165; gates sit at 580-630/2400 vs the champion.
- next20 found the rollout heuristic missed 14 of 38 verified winning turns, 6 of them needing two actions.

## Step 1: write the brief
Default choice: **smarter simulated opponents in late rollouts.** In rollouts, let each simulated player check for a win within
one or two actions (bounded work cap per decision, own observation only) before falling back to the rollout heuristic. Also try
the cheapest way to buy back latency headroom if p95 gets close to 50 ms (for example caching forecast results across the
adaptive stages, or skipping the extra worlds when the leader is far ahead).
Pick something else only with clear evidence that it is better. Write it as `tasks/25_<short_name>.md` (goal, design, files you
own, gating, acceptance) before writing any code. Screen on reused screen seeds, freeze the chosen settings on disk, then confirm once.

## Step 2: carry it out
- Gate against the current champion `v3a-combined`:
  - Fresh seeds starting at 9,100,000,000, all four seat rotations, at least 2400 games.
  - Install it as a new checkpoint (`checkpoints/<name>/best.pt` via a script, never overwriting an existing one) only if its
    95% Wilson lower bound vs 3x v3a-combined is above 25%, it stays >= 46% vs heuristics, and serving p95 is < 50 ms.
- If it does not pass, commit the code behind a flag anyway, report honestly, and name the next idea.
- Tests go in `tests/<short_name>/` and `tests/next24/`. `.venv\Scripts\python.exe -m pytest -q` must pass.
- Write `docs/<short_name>.md` and a short `docs/next24.md` (decision, numbers, next idea).
