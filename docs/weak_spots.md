# Where the Hard AI wins and loses

Measured 2026-12-23 with v7a-trader, trades on, using `tools/weak_spots.py`. No model changed.

**There is no weak opponent style. Decisions after setup supply about four times as much of its edge as the opening does.**

## Against each style

Three copies of one style, 300 boards, all four seats per board (1,200 games per row). Seeds start at 2,300,000,000,000.
The control puts HeuristicBot in the measured seat on the same boards. Intervals are nominal 95% Wilson.

| Opponents | Hard AI | HeuristicBot control |
| --- | ---: | ---: |
| city | 56.5% (53.7-59.3) | 26.5% |
| port | 55.2% (52.4-58.0) | 24.5% |
| army | 54.7% (51.8-57.5) | 28.5% |
| road | 53.9% (51.1-56.7) | 28.8% |
| heuristic | 51.8% (49.0-54.7) | 25.0% |
| raider | 50.5% (47.7-53.3) | 23.9% |

## Opening or later play

600 boards, 2,400 games per cell against three HeuristicBots. The opening is the two settlements and roads.

| | HeuristicBot plays on | Hard AI plays on |
| --- | ---: | ---: |
| HeuristicBot opening | 25.0% | 47.1% |
| Hard AI opening | 32.0% | 52.1% |

Paired by board, with 95% intervals that treat the four rotations of a board as one sample:

- Hard's play is worth +20.1 +- 2.2 points after its own opening and +22.1 +- 1.7 after HeuristicBot's.
- Hard's opening is worth +5.0 +- 2.4 points when Hard plays on and +7.0 +- 1.8 when HeuristicBot does.

This splits the edge over HeuristicBot. It does not show how much room for improvement remains in either part.

## Descriptive only

- By quarter of dice luck (cards rolled minus expected, per roll), Hard wins 34.1%, 45.5%, 59.3% and 76.3%.
- Hard opens with fewer pips than HeuristicBot does on the same boards (19.4 against 20.0). The swap above shows that this is not
  a flaw: its openings win more. Do not add a pip bonus on the strength of the correlation.
- In losses it averages 6.9 to 7.0 points, so most losses are not near-misses.

## Reproduce

```powershell
.venv\Scripts\python.exe tools/weak_spots.py --bot heuristic --boards 300 --out runs/weak_spots
.venv\Scripts\python.exe tools/weak_spots.py --boards 300 --out runs/weak_spots
.venv\Scripts\python.exe tools/weak_spots.py --bot hard --opening heuristic --fields heuristic --boards 600 --out runs/weak_spots
.venv\Scripts\python.exe tools/weak_spots.py --bot heuristic --opening hard --fields heuristic --boards 600 --out runs/weak_spots
```

For the diagonal of the table, extend the first two runs with `--fields heuristic --boards 600`.
