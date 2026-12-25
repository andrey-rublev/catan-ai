# More careful openings

`tools/opening_probe.py`, 2026-12-24. The first two settlements change and nothing else.

**The release gate missed on 2026-12-25: 1,235 of 4,800 wins (25.73%), and it needed 1,259. Not installed; the Hard AI is still v7a-turns.**

## Screen: passed

One seat opens the new way against three Hard AIs (v7a-turns), which also play on in its place. 300 fresh boards x 4 seats, seeds from
2,510,000,000,000. Each game is compared with the game in which that seat opens as usual. Equal openings give equal games, so most of the
luck cancels. The rule was fixed in the file before the first game: the better arm gets a release gate if it gains at least 1 win per 100 games.

| Opening | Changed | Losses turned into wins | Wins turned into losses | Extra wins per 100 games (95% by board) |
| --- | ---: | ---: | ---: | ---: |
| `blend`: rivals answer with forecasts of their own | 252/1200 | 59 | 40 | +1.58 +- 1.53 |
| **`deep`: the same, 4 finalists and repeated forecasts** | 421/1200 | 89 | 61 | **+2.33 +- 1.89** |

- `blend` is the `rival_blend` of [rival_opening.md](rival_opening.md). It gained +1.5 there too, with an older Hard AI, and missed its gate by five wins.
- `deep` was the better of two, so expect a little less than +2.3 on new boards. The two arms are not clearly different from each other.

## Release gate: missed

`runs/openings-v7a`, 2026-12-24 22:03 to 2026-12-25 00:30, with seeds from 2,520,000,000,000: `deep` on v7a-turns against three v7a-turns. The rule is the usual
one: at least 1,259 of 4,800 wins, at most 24 wins behind on 2,400 paired games against heuristics, p95 below 50 ms.

| Check | Result | 95% Wilson | Needed |
| --- | ---: | ---: | ---: |
| `deep` vs three v7a-turns | **1,235/4,800 = 25.73%** | 24.51-26.98% | 1,259 wins |
| `deep` vs three heuristics | 1,357/2,400 = 56.54% | 54.55-58.51% | 1,312 wins |
| v7a-turns vs three heuristics, same boards | 1,336/2,400 = 55.67% | 53.67-57.64% | |
| p95 on one pinned laptop core | 41.8 ms trades, 48.5 ms builds | | below 50 ms |

- Only the first check failed. The head-to-head result cannot be told apart from equal strength (25%).
- The rate is +0.7 points over 25%. The screen's +2.3 was the better of two arms, so a smaller gain on new boards was expected.
- These seeds are spent. Do not rerun this gate on others. The settings stay available and off by default.

## Settings

`docs/openings.json` holds `deep`: 4 finalists, every first pick forecast twice, every later pick four times, averaged. `OpeningSearch` in
`catan/rl/search.py` plays it, and a test compares it with the probe. It is off by default and older checkpoints load as before.

First picks are slow: with seven games running at once, the slowest pick of a game took 3.9 s at p95 (1.6 s for `blend`). The 50 ms limit covers all
decisions of a game, and openings were already in its slowest 5%, so it does not see this.

On one pinned laptop core, 20 games against heuristics from seed 2,518,000,000,000, p95 is 41.4 ms for trades and 47.8 ms for builds. The Hard AI takes
39.9 and 48.3 ms on the same boards. Time only with `OPENBLAS_NUM_THREADS=1` and nothing else on core 0: a first try without them read 574 ms.

`catan.rl.v10` cannot tune a champion with these settings yet. It stops with "Unsupported champion planner".

## Reproduce

```powershell
.venv\Scripts\python.exe tools/opening_probe.py --boards 300
```
