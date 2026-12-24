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
