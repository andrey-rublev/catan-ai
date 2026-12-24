# One answer however the board is turned

The board has six rotations and reflections that keep the harbours in place. The Hard AI's network answers about 4 points apart for the same
position turned or mirrored, which can only be error. `tools/symmetry.py` ([task 53](../tasks/53_symmetry.md)) averages its six answers, for win
values and for its ranking of moves, and trains nothing. The rule was fixed in the file before the first game.

**Result: missed. 620/2,400 = 25.83% against three Hard AIs** (95% Wilson 24.1-27.6%, bar 26.5%, seeds from 2,490,000,000,000). Nothing is installed.

- The match shows no gain. It cannot rule out a small one: anything from about 1 point worse to 2.6 points better than an even 25% fits.
- Averaging is also too slow as it stands. On 1,273 builds of six fresh games, one laptop core, limit 50 ms:

| Network | Mean | p95 | Builds changed |
| --- | ---: | ---: | ---: |
| Today | 14.0 ms | 40.9 ms | |
| Averaged | 31.3 ms | 91.5 ms | 7.9% |

So symmetry stays as extra training data, where it helped every fit ([value_probe.md](value_probe.md)), and no network is taught the averaged answers.

Turning the board needs no second encoding: a turned network is the same network with the columns of its first layer and the rows of its general
policy layer reordered. The tests check this against the real board, moves included.

## How much data would better values need?

The next idea is to learn values from games between Hard AIs, which cost far more than HeuristicBot playouts. `tools/value_need.py` measures how few
playouts are enough, on the 484,073 positions already saved from 2,050 games. Each fit sees only some of a position's 24 playouts, with a random
symmetry, 3 passes. Shares are of the present network's true error, on the 150 games that also chose the best pass:

| Positions | Playouts each | Playouts in all | Differences between turns | Single positions |
| ---: | ---: | ---: | ---: | ---: |
| 120,948 | 1 | 0.12 million | 4.1% | 8.1% |
| 484,073 | 1 | 0.48 million | 7.4% | 14.2% |
| 484,073 | 4 | 1.9 million | 9.7% | 16.5% |
| 484,073 | 24 | 11.6 million | 11.3% | 18.0% |

- **One playout per position is by far the best use of time.** It teaches about two thirds of what 24 do, at a 24th of the cost.
- The PC plays 5.8 whole games a second between `v7a-trader` seats (1,120 games in 193 s in v9a). Finishing from the middle of a game should take
  about half as long, so 20 hours would label roughly 800,000 positions once each. Extending the table, that explains about 9% of the differences.
- That is less than the network that explained 15.8% of the HeuristicBot differences and still won nothing. Only a better target can make up for it.
  This is not measured yet.
- v9a is a warning. By generation 176 it had learned from about 197,000 games between Hard AIs, outcomes included, and its 22 checks against
  `v7a-trader` total 6,542/26,400 = 24.8%. It differs in three ways: no symmetry, values blended with the search's own, and positions where a player
  moves rather than those where the search asks for a value.

So `rl_v11` should not start as a blind 20-hour run. [Task 54](../tasks/54_hard_values.md) stops after about six hours unless the network has learned.

## Reproduce

```powershell
.venv\Scripts\python.exe tools/symmetry.py match --games 600
.venv\Scripts\python.exe tools/symmetry.py latency --games 6
.venv\Scripts\python.exe tools/value_need.py
```
