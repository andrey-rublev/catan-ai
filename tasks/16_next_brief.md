# Task 16: pick, write and carry out the next improvement

Read AGENTS.md and tasks/ROADMAP.md first. You run on the laptop (CPU only, no GPU). The PC is busy for ~20 h with the
v5a run (`catan/rl/v5.py`, `catan/rl/v5_train.py`); do NOT edit those two files, `catan/engine/`, or anything under `runs/`.

## Current numbers
- Hard AI champion: `v3a-search2` (v3a-plus weights + forecast search): 30.0% vs 3x v3a-plus (95% LB 28.2%), 48.5% vs
  3 heuristics, serving p95 15 ms.
- v3a-plus: 27.5% vs 3x v3a, 41.7% vs heuristics.
- v4b (PPO league, 285 generations, 23 h): only generation 1 accepted; it scored 27.6% vs 3x v3a and 39.6% vs heuristics
  on confirmation, i.e. no better than v3a-plus. Pure longer PPO training has plateaued.
- Trading is in (opt-in), a heuristic sole proposer reached 31.3% vs 26.1% control.

## Step 1: write the brief
Choose the most promising idea that can be built AND measured on the laptop CPU without retraining a network for hours.
Strong candidates: an opening book for initial settlement placement built from many simulated openings; endgame tactics
(detect forced wins / blocking the leader within the search); better search value targets (VP margin); fixing a
weakness the style gauntlet (`bot_styles`) exposes. Write it as `tasks/17_<short_name>.md` (goal, design, files you own,
how it is gated, acceptance criteria) before writing any code.

## Step 2: carry it out
- Gate the result against the current champion `v3a-search2` with fresh seeds, all four seat rotations, at least 2400 games:
  install as a new checkpoint/serving option only if its 95% Wilson lower bound vs 3x v3a-search2 is above 25% and it stays
  at or above 46% vs heuristics, with serving p95 under 50 ms. Never overwrite an existing checkpoint.
- If it does not beat the champion, still commit the code behind a flag, report the numbers honestly, and propose the next idea.
- Tests in `tests/`, `.venv\Scripts\python.exe -m pytest -q` must pass. Write `docs/<short_name>.md` with results.
