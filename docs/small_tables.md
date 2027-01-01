# Hard and Expert at tables of two and three

Hard and Expert learned four-player games only, so smaller tables used to get Medium instead. Now the missing players take the
last seats without pieces or cards, and the same networks and searches play on (`catan/rl/empty_seats.py`). Nothing was trained.

## The match

One seat against Mediums, 2,000 boards per table size, rotated over the seats, player trades on (`tools/small_tables.py`; rules
fixed before the match, seeds from 2,905,000,000,000). A version passes if its whole 95% interval is above an equal share.

| Table | Equal share | Hard | Hard with Medium's opening | Expert |
|---|---|---|---|---|
| 3 players | 33.3% | **71.2%** (70.0 to 72.4) | 64.9% (63.8 to 65.9) | **70.0%** (68.8 to 71.2) |
| 2 players | 50.0% | **72.9%** (71.6 to 74.3) | 70.5% (69.3 to 71.7) | **73.3%** (72.0 to 74.7) |

All passed. Hard's own opening beat Medium's at both sizes, so it is kept. Expert was no stronger than Hard here: -1.2 points
(-2.4 to 0.0) with three players and +0.4 (-0.9 to 1.6) with two.

## Win chances

With empty seats the network's chances add up to about 140% for most of a game. Scaled to add up to one, they fit better who
really won (Brier score 0.166 instead of 0.175 with three players, 0.163 instead of 0.186 with two; Medium bots, 1,459 and
2,270 games). The app, the recap and both coaches scale them. Four-player numbers are unchanged.

## Not done

- Networks trained on small tables.
- Custom islands, where Medium still plays (`docs/custom_maps.md`).
