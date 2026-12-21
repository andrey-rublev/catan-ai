# Task 24 — Keep v3a-combined

The [12-step rollout search](rollout_finish.md) won 610/2,400 games
against three v3a-combined bots (25.42%, 95% Wilson lower bound 23.72%).
It won 1,221/2,400 against heuristics (50.88%). Serving p95 was 111.17 ms.
The champion and latency gates failed. No checkpoint was installed.

The opt-in search converted 24/24 short wins in replay, up from 16/24.
It changed only 4/3,738 actual choices in a separate comparison. Reducing
adaptive sampling to one to four worlds reached 48.92 ms p95 on reused
boards. Strength at that budget is unknown.

Next, measure how often the opening forecast assumes a strong return
site will remain available when a champion rival would take it. Test
more realistic rival replies during setup.
