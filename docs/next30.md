# Task 30 — Keep v3a-combined

The [distilled blend](distilled_rival.md) won 599/2,400 against three
champions (24.96%, 95% Wilson lower bound 23.27%). It needed 642 wins.
It won 1,224/2,400 against heuristics (51.00%). Serving p95 was 36.85 ms
and first-pick p95 was 392.98 ms. No checkpoint was installed.

Held-out top-1 agreement rose from 51.35% to 56.88% and top-3 from
78.54% to 83.75%. The blend changed 476 first picks, gaining 81 wins
and losing 82. The reduced-budget rollout combination won 70/320 on
the screen and exceeded 50 ms overall. Both opening modes remain opt-in.

Next, train on Task 28's score changes for each of the three finalists.
This directly targets the first-pick decision and avoids accumulating
errors from a sequence of predicted rival moves.
