# Does an even deeper trade search make Expert stronger?

Expert has no 50 ms limit, and the value network in C makes room for more (docs/wide_offers.md). The result also says how much Hard could still gain from searching trades more widely:
if the deep version is no better than Expert, more width is not the way.

| | turns listed | kept | offers put to the reply model | tried | worlds | worlds to confirm a deal | worlds for replies |
|---|---|---|---|---|---|---|---|
| Expert today | 60 | 3 | 16 | 6 | 8 | 24 | 8 |
| deep | 200 | 5 | 40 | 12 | 32 | 64 | 24 |

Both use the compiled value network, which gives the same values as Expert's own up to the last bits.

## Rules, fixed before the match
- 1,200 fresh boards x 4 seats, seeds from 2,872,000,000,000. On each board both versions play from every seat against three v11a-offers. Every seat has its own bot, trades on.
- One look, at the end. The deep version replaces Expert only if its lead over Expert on these boards is above 0 with its whole 95% interval (boards resampled), and its
  thinking time stays fine in the app. No second version on these boards.
- It runs on the PC as the queue's job `catan-deep-expert`: 26 processor threads, no graphics card. Finished boards are kept, so it can be stopped at any time.

    .venv\Scripts\python.exe -u tools\deep_expert.py --workers 26

## Result (2026-12-27): missed, so Expert stays as it is
| | wins of 4,800 against three v11a-offers | rate | thinking a game |
|---|---|---|---|
| Expert today | 1,303 | 27.15% | 5.7 s |
| deep | 1,363 | 28.40% | 14.9 s |

The lead is 1.25 points, 95% interval -0.23 to 2.73. It includes 0, so by the rule above the deep version does not replace Expert. A small gain is possible but not shown,
and it would cost 2.6 times the thinking. These boards are used up: any later version needs new ones.
