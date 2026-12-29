# A value network that knows the island's shape

`tools/board_values.py`. The rules are at the top of that file, fixed before the first full fit.

Hard's value network reads the board as one flat list of 1,684 numbers, so it has to learn every corner separately. More games of the same kind stopped
winning ([more_values.md](more_values.md)), and a bigger flat network learned the luck in the results ([hard_values.md](hard_values.md)). The new network
passes messages between hexes, corners, edges and the table, with the same weights everywhere on the island. Turning the board changes nothing.

## Trial on the laptop: it learns more from the same games

Every network here started from scratch and learned from the same 154,425 positions of the laptop's first 3,400 games. Squared error on the 963 held-out
games, in thousandths below the better of two flat networks (learning rates 1e-3 and 2e-4; 95% by game):

| Network | Lead over the flat one |
| --- | ---: |
| small, 32 units, 3 rounds | **+2.19** (1.58 to 2.80) |
| medium, 64 units, 4 rounds | **+2.78** (2.14 to 3.43) |

This is 4% of the games, so all of them are still 7 to 8 thousandths behind Hard's own values. It shows only that the shape helps with few games. With all
of them the flat network may have caught up.

## The full run: PC queue job `catan-board-values`

All 80,594 games, 5 passes, both sizes. It goes on only if the network that the choosing games pick beats the best flat network from the same games (whole
95% interval) and leads Hard's own values by at least 1.6 thousandths. Exit code 3 means it did not. Results: `runs/board_values/result.json`.

If it goes on, it still needs compiled code, a speed check on the laptop (45 ms p95) and its own match against three Hard AIs.

## Result: it passed (2026-12-29), but it is too slow to play

Held-out games, in thousandths of squared error (95% by game). "+ flat" is averaged with v12's values in log-odds:

| Network | Lead over the best flat one (v12) | Lead over Hard's own values |
| --- | ---: | ---: |
| small | -0.34 (-0.82 to 0.15) | +0.47 (-0.03 to 0.97) |
| small + flat | +0.76 (0.51 to 1.00) | +1.56 (1.25 to 1.87) |
| medium | +0.41 (-0.07 to 0.89) | +1.22 (0.71 to 1.72) |
| **medium + flat**, picked by the choosing games | **+1.08** (0.84 to 1.32) | **+1.88** (1.57 to 2.20) |

**Speed.** With the settings of `runs/settings-v11a`, Hard judges up to 790 positions for an offer and 840 for a build (p95, four games). On one PC core in
PyTorch the medium network takes 0.27 ms for each and the small one 0.08 ms: about 230 and 65 ms for one decision, of 45 allowed for everything. Compiled code
would have to be more than ten times faster than PyTorch, so it was not written.

**Next:** `tools/value_lesson.py` teaches the judgement of medium + flat to a network of today's shape, which costs no time. Its rules are at the top of that
file, fixed before the first fit. PC queue job `catan-value-lesson`, results in `runs/value_lesson/result.json`. The slow network could also be tried in
Expert, which has more time.
