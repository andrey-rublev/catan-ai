# Task 16 — Balanced opening forecasts

**Keep v3a-search2 as champion.** The [Task 17 experiment](../tasks/17_balanced_opening.md)
adds an opt-in settlement planner that balances dice outcomes across simulated
openings and considers up to three extra high-production sites. It uses the
champion's weights. Existing checkpoints keep their current behavior.

The CPU audit used all four seats on 600 fresh boards per field. The candidate
won 622/2,400 games (25.92%) against three champions. Its 95% Wilson lower bound
of 24.20% missed the required 25%. It passed both other checks with 1,163/2,400
wins (48.46%) against three heuristics and 16.52 ms serving p95. No checkpoint
was installed.

Run the task checks from the repo root with
`.venv\Scripts\python.exe -m pytest -q -x tests/next16`. These exercise the
planner and verify the [saved audit](balanced_opening.json) without rerunning
4,800 games. The [experiment report](balanced_opening.md) includes the full
benchmark command and the separate checkpoint publication tests.

The next experiment should check for guaranteed wins within three actions
before pruning moves. In 40 diagnostic games, the champion missed nine such
opportunities and later lost in four of those cases.
