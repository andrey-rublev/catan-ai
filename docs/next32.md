# Task 32 - Keep v3a-combined

The [robber tile rule](robber_pressure.md) won 627/2,400 against three
champions (26.125%, 95% Wilson lower bound 24.41%). It gained 122 wins
and lost 95 on matched boards, finishing 15 wins below the gate. It won
1,200/2,400 against three heuristics. Serving p95 was 31.23 ms and
first-pick p95 was 300.33 ms. No checkpoint was installed.

The loss analysis covered 1,200 games in each field. Same-victim tile
selection ranked first, with substantial uncertainty. It tied the
tile-plus-knight rule at 86/320 on the screen and won the preset tie break.

Next, preserve the victim's blocked production when increasing total
denial. On the original logs, the new tile would block 924 more units
in total but 301 fewer from the intended victim, holding later play fixed.
