# The value network's own mistakes

Search is close to the best it can do with today's value network ([turn_teacher.md](turn_teacher.md)). `tools/value_probe.py` asks whether that
network is wrong in ways that cost games. The rule was fixed in the file before the first judged position.

**Result: yes. Better estimates of the same turns gain +99.2 +- 23.5 win points per 100 turns, against a bar of 20.** On the same kind of scale,
turn plans were worth about 131, by the network's own estimate, and won 2.7 points at their gate.

110 fresh games by the Hard AI (`v7a-turns`, seeds from 2,470,000,000,000), 903 positions. All intervals are 95%, by game.

## Choosing turns

The Hard AI's own turn against the four best other turns. HeuristicBots play each to the end 600 times to choose, and 600 separate times to score:

| Who chooses | Turns changed | Win points per 100 turns |
| --- | ---: | ---: |
| Playouts, leading by over 1 standard error (primary) | 27.5% | **+99.2 +- 23.5** |
| Playouts, any lead | 43.7% | +98.9 +- 24.7 |
| Playouts, leading by over 2 standard errors | 14.2% | +84.4 +- 23.0 |
| Today's evaluator with 128 worlds, over 1 standard error | 19.0% | +0.7 +- 16.0 |

- More sampling with today's network is worth nothing, again. The gain comes only from knowing better what a position is worth.
- The gap between two turns is 6.5 points (root mean square). Today's evaluator misjudges that gap by 4.5 points, but without a general tilt:
  one point of its lead is worth 1.04 points in playouts.

## Is a HeuristicBot playout the right target?

Partly. 852 leaves, where the search asks for a value, were also played out 8 times by four trading Hard AIs (`v7a-trader`):

- Where HeuristicBots disagree with the network, Hard AI games confirm **54%** (44-64%) of the difference. So a target should move about half way,
  and the +99 above is likely to be nearer 50 in games between Hard AIs.
- Against Hard AI games the two are about equally wrong: squared error 0.0112 for the network and 0.0089 for the playouts (difference 0.0023 +- 0.0031).

## Where the network is wrong

Playout noise is subtracted from the error. Bias is the network minus Hard AI games.

| Leaves | Count | Network | Hard AI games | Bias, points | Error (rms), points |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 852 | 29.0% | 27.0% | +2.0 +- 1.1 | 10.6 |
| Before turn 24 | 229 | 27.0% | 26.3% | +0.8 +- 2.2 | 9.8 |
| Turns 24-47 | 293 | 28.4% | 26.1% | +2.3 +- 1.7 | 9.4 |
| Turn 48 on | 330 | 30.9% | 28.3% | +2.6 +- 1.7 | 12.0 |
| Own points 2-4 | 561 | 23.8% | 22.1% | +1.7 +- 1.1 | 8.4 |
| Own points 5-7 | 217 | 30.1% | 28.6% | +1.5 +- 2.2 | 11.2 |
| Own points 8 or more | 74 | 65.3% | 59.5% | +5.9 +- 5.6 | 19.7 |
| A rival at 8 or more | 103 | 21.3% | 17.0% | +4.3 +- 3.2 | 14.4 |
| Longest road or largest army still open | 356 | 28.8% | 26.8% | +2.0 +- 1.7 | 8.8 |
| 0-3 cards | 161 | 24.5% | 22.1% | +2.4 +- 2.3 | 7.6 |
| 4-7 cards | 477 | 26.7% | 25.6% | +1.1 +- 1.6 | 10.8 |
| 8 or more cards | 214 | 37.5% | 33.8% | +3.7 +- 2.3 | 12.0 |

Errors are largest near the end of the game. The groups overlap and the small ones are uncertain. Open award races are not a special weakness.

## Refit: too little learned, no gain in games

`tools/value_refit.py` trains a separate value network, leaving the policy alone. 1,000 Hard AI games (seeds from 2,471,000,000,000) gave
247,130 leaves, each played out 24 times by HeuristicBots. The target moves 0.54 of the way from the network to that average. The rules were
fixed before the first training game; the match was raised from 300 to 600 boards after a timing test and before any judged game.

| Check | Result | Needed |
| --- | ---: | ---: |
| Held-out error explained, best of 6 passes | 15.3% | |
| Offline, 839 fresh positions, win points per 100 turns | +10.7 +- 16.8 | |
| **Real games against three Hard AIs, seeds from 2,473,000,000,000 (primary)** | **607/2,400 = 25.29%** (95% Wilson 23.6-27.1%) | 26.5% |

**Missed.** Nothing is installed, and a 20-hour `rl_v11` run is not justified by this.

Data is the visible limit. The network overfits after one pass, and every doubling of the data helps by about the same amount (one pass each):

| Training games | 110 | 225 | 450 | 900 |
| --- | ---: | ---: | ---: | ---: |
| Held-out error explained | 8.8% | 10.6% | 12.8% | 14.9% |

Lower error alone may not be enough: the probe's gain needs the *difference* between two turns of one position, a smaller and harder target.

## Training on differences: learned much more, still no gain in games

`tools/value_gaps.py` ([task 52](../tasks/52_value_gaps.md)) trains on groups of up to 5 turns of one position, played out on shared hidden cards and
dice, and adds the squared error of the differences within a group to the loss. It also shows each position under a random one of the board's six
rotations and reflections that keep the harbours in place. Rules were fixed before the first training game. 1,400 games from seed
2,480,000,000,000 (1,050 to fit, 150 to choose, 200 to test), plus the refit's 1,000.

Share of the error in the differences between turns that each network explains, choosing games, best of 8 passes:

| Loss | As dealt | With symmetry |
| --- | ---: | ---: |
| Plain | 8.8% | 12.0% |
| Differences x 10 | 11.3% | 14.1% |
| Differences x 40 | 11.6% | 13.8% |
| Differences x 10 and the refit's games (chosen) | | **14.9%** |

Without the refit's games, a quarter, half and all of the data explained 10.8%, 11.8% and 14.1%.

| Check of the chosen network | Result | Needed |
| --- | ---: | ---: |
| Test games, differences explained; the earlier refit explains 9.8% | 15.8%, lead 6.0 points (4.9-7.4) | lead above 0 |
| Offline, 814 fresh positions, win points per 100 turns | +47.7 +- 24.2 | |
| **Real games against three Hard AIs, seeds from 2,482,000,000,000 (primary)** | **588/2,400 = 24.50%** (95% Wilson 22.8-26.3%) | 26.5% |

**Missed.** Nothing is installed.

- The offline check scores turns by HeuristicBot playouts, which is also what the network was taught. It got better at that and won no more games. The
  likely reason is the target: what wins against HeuristicBots is not what wins against Hard AIs. This is not proven, since the match alone cannot
  rule out a gain of about one point.
- Offline gains scored by HeuristicBot playouts should no longer be used to choose value networks.
- Symmetry helps whatever the target is. Today's network moves by about 4 points when the same position is turned or mirrored, which can only be
  error. (That figure is from two games.) Averaging its six answers, with no training at all, explains 4.5% of the error in differences.

## Next

The averaged network [missed too](symmetry.md), so the next target is games finished by Hard AIs: `tasks/54_hard_values.md`. The first refit repeated
on the PC with 8,000 games (2026-12-24) explained 21.2% of the squared error on its held-out games, and the match **missed**: 581/2,400 = 24.21% (95% Wilson
22.5-26.0%, bar 26.5%). No more data goes into this recipe. The three HeuristicBot-taught networks together won 1,776/7,200 = 24.67%.

## Reproduce

```powershell
.venv\Scripts\python.exe tools/value_probe.py --games 110
.venv\Scripts\python.exe tools/value_refit.py collect --games 1000
.venv\Scripts\python.exe tools/value_refit.py fit
.venv\Scripts\python.exe tools/value_refit.py judge --games 60
.venv\Scripts\python.exe tools/value_refit.py match --games 600
.venv\Scripts\python.exe tools/value_refit.py fit --limit 450 --epochs 1
.venv\Scripts\python.exe tools/value_gaps.py collect --games 1400
.venv\Scripts\python.exe tools/value_gaps.py fit
.venv\Scripts\python.exe tools/value_gaps.py judge --games 60
.venv\Scripts\python.exe tools/value_gaps.py match --games 600
```
