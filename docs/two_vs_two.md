# Two against two

The user asked for a full test of our best AI, two against two, against our strategy bots and the other bots we found online.

At every table sit two Experts and two copies of one rival. Catan has no teams, so nobody helps a partner: each plays to win, and a side wins when either of its two players does.
**An equal player would win 50%.** Expert is the app's Expert as it is today (`v11a-offers` with its wide offer search where players trade, and its deeper whole turns where they do not).
The two Experts share nothing.

| Rivals | Engine | Player trades | Games |
|---|---|---|---|
| ours: medium, city, road, army, port, raider | ours | on | 1,200 each |
| Catanatron ValueFunction, and AlphaBeta depth 2 | theirs | it has none | 1,200 each |
| Charlesworth's network | his | off, as he plays it | 1,200 |
| JSettlers SMART | theirs | on | 1,200 |
| Charlesworth's search player, 10 s and 8 processes a decision | his | off | 60 |

- 200 boards, each with all six ways to seat the pairs (JSettlers seats at random; the search player gets 10 boards). Everything is counted; the 95% intervals resample boards.
- House rules of the other engines: docs/rivals.md.
- PC queue jobs `catan-2v2` and `catan-2v2-search`. Both resume. Code: `tools/rivals/two_vs_two.py`, in `Downloads\\GitHub\\catan-bots\\teams` on the PC.
- The connections were tried first with six games against each of AlphaBeta, Charlesworth's network, SMART and raider. Those games are not counted.

## Results (Dec 28, 2026)

| Rivals | Wins | Games | Rate | 95% interval |
|---|---|---|---|---|
| ours: medium | 1,004 | 1,200 | 83.7% | 81.2 to 86.0 |
| ours: city | 1,020 | 1,200 | 85.0% | 82.6 to 87.3 |
| ours: road | 1,006 | 1,200 | 83.8% | 81.5 to 86.1 |
| ours: army | 1,029 | 1,200 | 85.8% | 83.7 to 87.8 |
| ours: port | 1,028 | 1,200 | 85.7% | 83.3 to 87.9 |
| ours: raider | 1,022 | 1,200 | 85.2% | 83.0 to 87.3 |
| Catanatron ValueFunction | 1,130 | 1,200 | 94.2% | 92.8 to 95.4 |
| Catanatron AlphaBeta depth 2 | 1,082 | 1,200 | 90.2% | 88.4 to 91.9 |
| JSettlers SMART | 1,114 | 1,192 | 93.5% | 92.0 to 94.8 |
| Charlesworth's network | 1,176 | 1,200 | 98.0% | 97.2 to 98.8 |
| Charlesworth's search player | 57 | 60 | 95.0% | 86.3 to 98.3 |

The search player's interval is a Wilson interval, because it only has 10 boards (resampling those gives 90 to 100). `catan-2v2-search` finished all 60 games with exit code 0.

What went wrong on the way:

- **Charlesworth's network.** There a point card only counts once it is played, so a rival can hold more points than our AI believes possible, and its
  guess of the hidden cards crashed `catan-2v2` after 152 saved games. `fit_points()` in `tools/rivals/common.py` now makes room for those cards, and a crash
  costs one game. Our AI itself is unchanged. The first version of that fix (`catan-2v2-finish`) took their player number for our seat. Its 174 saved games
  are not counted (`network-wrong-seats.jsonl.bak`). `catan-2v2-finish-2` played the other 1,048 without a crash.
- **JSettlers SMART: 8 of the 1,200 games are missing**, so `catan-2v2-finish-2` also ended with exit code 1. Its server sometimes loses a trade, which stops it after
  20 s with up to 4 unsaved games: 17 times in the first job and 6 times in the last. The cause was not found. Whatever the 8 games gave, the rate would lie between
  92.8% and 93.5%. Look into it before using this connection for a close comparison.
