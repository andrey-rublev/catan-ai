# Task 27 - Keep v3a-combined

The [blended rival forecast](rival_opening.md) won 637/2,400 against
three champions (26.54%, 95% Wilson lower bound 24.81%). It needed 642.
It won 1,184/2,400 against heuristics (49.33%) and served at 29.07 ms p95.
No checkpoint was installed. Both new opening settings remain opt-in.

The blended policy changed 513 first picks and gained 37 wins across
the three eligible seats. On reused positions, first-pick p95 rose
from 294 ms to 1,099 ms. Next, distill the champion's setup replies
into a cheap rival policy and keep the draft planner for our return.
