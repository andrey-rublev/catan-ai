# Values from today's Hard AI's own games (`rl_v13`)

`tools/offer_values.py`. The rules are at the top of that file, committed before the first fit.

v11a-offers still judges positions with the network of [hard_values.md](hard_values.md). It learned from games that v7a-trader finished, and v7a-trader
made few trades. Today's Hard searches for trades on every turn, so the worth of a hand may have changed. Twice as many games of the old kind won
nothing ([more_values.md](more_values.md)). This run changes the kind of game instead.

## What is different

| | `rl_v11`, `rl_v12` | `rl_v13` |
| --- | --- | --- |
| Players | v7a-trader | v11a-offers |
| Label | each position finished once more on its own | the result of the game it came from |
| Positions per game | about 47 | 16, of which 4 are seen by a player who is not to move |

Sixteen positions that share one result say less than sixteen separate results. In return a whole game costs only about 6 seconds on one core, and every
game is a new board.

## Steps on the PC

1. 200 blocks of 20 held-out games.
2. Five hours of games, then a fit from today's network. It stops unless the error on the held-out games is smaller, whole 95% interval.
3. Up to 18 hours of games, the same fit and the same check.
4. One v11a-offers with the new values against three v11a-offers, 1,200 boards x 4 seats from seed 2,820,000,000,000. The bar is 26.5%, 1,272 wins.

Start or resume it with `runs\run-offer-values.cmd`. Results: `runs/offer_values/first.json`, `final.json` and `match.json`, log `runs\offer_values.log`.
**If the match passes**, run the release gate with `--values runs/offer_values/value.npz` for v11a-offers on both sides and fresh seeds, then time it
on the laptop. The small network that ranks turns for Hard (`offer_rank.npz`) was taught by today's values and stays as it is.

## Checked

`tests/offer_values`: a block of games repeats exactly, and the match plays the moves of the bot that the release gate would build.

## Result: stopped at the five-hour check
After 5 hours and 31,080 training games, the new values predicted the held-out games slightly better, but not clearly: a gain of 0.31 (95% -0.27 to 0.90) for the seat's own
turns, where the whole interval had to be above 0. For the other seats' turns it was 1.14 (0.28 to 1.99), which the rule does not count. So there were no more games and no match.
