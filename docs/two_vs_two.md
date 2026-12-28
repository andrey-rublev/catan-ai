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
