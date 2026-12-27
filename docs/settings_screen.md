# Which of Hard's settings win games?

Most of Hard's 18 settings below were guessed, or judged by the network's own estimates. Tuning runs (`rl_v8`, `rl_v10`) and single matches of 2,400 to 4,800 games could not see
effects of half a point: luck alone moves such a match by up to 1.8 points either way. `tools/settings_screen.py` uses the PC's free processor differently. In every game all four seats draw every
setting at random, so each game says something about all of them at once.

## Settings
| Setting | Values, today's in **bold** |
|---|---|
| answering offers: least gain, share of the rival's gain | .005 **.012** .024, .25 **.55** .9 |
| own offers: share of the partner's gain, extra per point behind, deficit | .1 **.35** .65, .05 **.15** .3, 0 **.004** .01 |
| no trades with a player at so many points | 7 **8** 9 |
| least gain of an own offer | 0 **.003** .009 |
| planner: prior, temperature, close gap, draft weight, defence from | .04 **.08** .16, .6 **1** 1.6, .025 **.045** .08, 0 **.008** .02, 7 **8** 9 |
| whole turns: standard errors and lead needed | .5 **1** 1.6, .003 **.01** .02 |
| offer search | **offers2**, offers3 (docs/wide_offers.md) |
| value network | **v11**, v12 (docs/more_values.md), v13 (docs/offer_values.md) |
| rounds played before a position is judged | **1**, 2 |
| the robber's tile chosen by search | **no**, yes |

The two newer networks predict held-out games better but could not be told from luck in matches, or had none.

## Rules, fixed before the first game
1. **Screen:** 13 hours of games on 26 threads, boards from seed 2,873,000,000,000. A conditional logit (which of the four seats wins, given their settings and seat) gives each value's effect.
   For each setting the best value replaces today's only if it leads by more than 2 standard errors. With none, the run stops. Effects are assumed to add up.
2. **Confirmation, one look:** today's Hard with all chosen values against three of today's Hard, 6,000 fresh boards x 4 seats from seed 2,874,000,000,000. It passes if the whole 95% interval,
   boards resampled, lies above 25%. That takes about 25.6%. This replaces the usual bar of 26.5% because there are ten times as many games.
3. **After a pass:** time it on one idle laptop core (45 ms p95). Settings that make it too slow are taken out and the rest needs a new confirmation on new boards.
   Then the release gate's check against HeuristicBots (at most 24 fewer wins). A second screen around the new settings can follow.

With about 200,000 games the standard error of one effect should be near 0.1 points of win chance.

`tests/settings_screen`: today's levels play exactly like today's Hard, every setting reaches the bot, and planted effects are found.
