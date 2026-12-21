# Task 20 — Combined search

**Installed v3a-combined as Hard AI.** The [Task 21 screen](combined_search.md)
selected balanced openings, endgame tactics and adaptive rollouts on
unchanged v3a-search2 weights. The preset won 90/320 screen games.

On fresh boards starting at 9,000,000,000 it won 643/2,400 against three
v3a-search2 bots (26.79%, 95% Wilson lower bound 25.058%). That is one
win above the minimum. It won 1,206/2,400 against three heuristics
(50.25%) and served at 33.78 ms p95. All three gates passed.

Run `.venv\Scripts\python.exe -m pytest -q tests/next20 tests/combined_search`
to check the planner, selection, recorded gate and publication safeguards.

Next, test a two-action finish search for simulated opponents in late
rollouts. The rollout heuristic missed 14 of 38 verified winning turns
in a separate replay, including six that needed two actions.
