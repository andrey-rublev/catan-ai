# Task 20: pick, write and carry out the next improvement

Read AGENTS.md, tasks/ROADMAP.md, docs/next16.md, docs/next18.md, docs/balanced_opening.md and docs/endgame.md first.
You run on the laptop (CPU only). Another agent is editing `web/` and `catan/server/` in parallel. Do NOT edit those, or
`catan/engine/`, `catan/rl/v5.py`, `catan/rl/v5_train.py` or anything under `runs/` that you did not create.

## Current numbers
- Hard AI champion: `v3a-search2` (v3a-plus weights + forecast opening search): 30.0% vs 3x v3a-plus (LB 28.2%), 48.5% vs
  3 heuristics, serving p95 15 ms.
- Two near-misses, each gated alone vs 3x v3a-search2 on 2400 fresh games:
  - balanced opening: 25.9% (LB 24.2%)
  - endgame tactics: 26.04% (LB 24.33%), 49.9% vs heuristics, p95 29 ms

  Both are behind flags.
- v5a (PC, PPO with trades + style pool) has accepted only generation 1 so far.

## Step 1: write the brief
Default choice: **combine the near-misses and tune them.** Enable balanced opening and endgame tactics together. Then tune their key
parameters with a careful screen: reuse screen seeds, then freeze the settings before a fresh confirmation, to avoid selection bias.
Also try the cheapest remaining search idea you find in the docs (for example, more rollout worlds only on close decisions,
or a stronger rollout opponent in the midgame).
Pick something else only with clear evidence that it is better. Write it as `tasks/21_<short_name>.md` (goal, design, files you own,
gating, acceptance) before writing any code.

## Step 2: carry it out
- Gate against the current champion `v3a-search2`:
  - Fresh seeds starting at 9,000,000,000, all four seat rotations, at least 2400 games.
  - Install it as a new checkpoint (`checkpoints/<name>/best.pt` via a script, never overwriting an existing one) only if its 95% Wilson
    lower bound vs 3x v3a-search2 is above 25%, it stays ≥ 46% vs heuristics, and serving p95 is < 50 ms.
- If it does not pass, commit the code behind a flag anyway, report honestly, and name the next idea.
- Tests go in `tests/<short_name>/` and `tests/next20/`. `.venv\Scripts\python.exe -m pytest -q` must pass.
- Write `docs/<short_name>.md` and a short `docs/next20.md` (decision, numbers, next idea).
