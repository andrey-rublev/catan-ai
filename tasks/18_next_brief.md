# Task 18: pick, write and carry out the next improvement

Read AGENTS.md and tasks/ROADMAP.md first. You run on the laptop (CPU only, no GPU). The PC is busy until ~2026-12-21 06:00
with the v5a run (`catan/rl/v5.py`, `catan/rl/v5_train.py`); do NOT edit those two files, `catan/engine/`, or anything under `runs/`.

## Current numbers
- Hard AI champion: `v3a-search2` (v3a-plus weights + forecast search): 30.0% vs 3x v3a-plus (95% LB 28.2%), 48.5% vs
  3 heuristics, serving p95 15 ms.
- Task 17 (balanced opening forecast, `SearchConfig(balanced_opening=True)`): 25.9% vs 3x v3a-search2 (LB 24.2%, gate
  missed), 48.5% vs heuristics, p95 16.5 ms. Kept behind its flag. See docs/balanced_opening.md and docs/next16.md.
- docs/next16.md found that in 40 diagnostic games the champion missed 9 guaranteed wins reachable within three actions
  and later lost 4 of those games.
- v5a (PPO with trades + style pool, PC) at generation 109: only generation 1 accepted so far; gates ~25.6% vs champion.

## Step 1: write the brief
Default choice: endgame tactics. Before pruning moves, search for a win reachable this turn within a few actions
(builds, dev cards, harbor/bank trades, largest army / longest road swings) and for moves that stop an opponent's
imminent win (robber on the leader, blocking roads). Pick something else only if you find clear evidence it is better.
Write it as `tasks/19_<short_name>.md` (goal, design, files you own, how it is gated, acceptance criteria) before writing any code.

## Step 2: carry it out
- Gate the result against the current champion `v3a-search2` with fresh seeds, all four seat rotations, at least 2400 games:
  install as a new checkpoint/serving option only if its 95% Wilson lower bound vs 3x v3a-search2 is above 25% and it stays
  at or above 46% vs heuristics, with serving p95 under 50 ms. Never overwrite an existing checkpoint.
- If it does not beat the champion, still commit the code behind a flag, report the numbers honestly, and propose the next idea.
- Tests in `tests/`, `.venv\Scripts\python.exe -m pytest -q` must pass. Write `docs/<short_name>.md` with results and a
  short `docs/next18.md` summary (decision, numbers, next idea).
