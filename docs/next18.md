# Task 18 — Endgame tactics

**Keep v3a-search2.** [Task 19](../tasks/19_endgame.md) added a bounded
search for immediate finishes and defensive moves behind
`SearchConfig(endgame=True)`. It converted all nine missed turns in the
40-game diagnostic replay. No new checkpoint was installed.

The [CPU gate](endgame.json) covered all four seats on each of 600 fresh
boards per field. The candidate won 625/2,400 games against three champions
(26.04%, 95% Wilson lower bound 24.33%). It needed 642 wins. Against three
heuristics it won 1,197/2,400 (49.88%). Serving p95 was 29.46 ms.

Run `.venv\Scripts\python.exe -m pytest -q -x tests/next18` from the repo
root to check the tactics and saved results without replaying the league.

Next, estimate rivals' chances of finishing next turn using sampled hands,
hidden points and rolls. In the replay, 18 of the 39 winners who acted on
their last turn began it below eight visible points. The [report](endgame.md)
includes the replay findings, limitations and reproduction commands.
