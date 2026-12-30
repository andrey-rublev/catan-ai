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

## Result: passed and installed as v12a-taught
**The screen** (105,960 games, 2026-12-28) moved four settings. In points of win chance for one such seat among three others:

| Setting | Change | Effect | Standard errors |
|---|---|---|---|
| rounds played before a position is judged | 1 to 2 | +1.15 | 8.6 |
| offer search | offers2 to offers3 | +1.04 | 7.8 |
| value network | v11 to v12 | +0.82 | 5.0 |
| no trades with a player at so many points | 8 to 9 | +0.38 | 2.3 |

The last one is weak: with 32 values compared, one of that size can be luck. v13 was clearly worse (-0.86, 5.2 standard errors). No other value led by 2.

**The confirmation** passed: 6,741 of 24,000 = **28.09%** against three of today's Hard (95%, boards resampled, 27.57% to 28.62%).
The screen had predicted +3.38 points; the match gave +3.09.

**Speed** (2026-12-28, 40 games): all four winners together take **1.15 times** as long as today's Hard in p95 (offers 47.7 against 44.9 ms, builds 60.2 against 52.2 ms, on the
busy PC). That is within the 1.9 below, so nothing is left out. On the laptop `offers3` alone once took 35.0 and 39.6 ms, so expect up to about 41 of the 45 ms there.

**The release gate passed** (2026-12-28, `runs/settings-v11a/result.json`, 9,600 games on boards from seed 2,876,000,000,000): 1,344 of 4,800 = 28.0% against three of
today's Hard (26.7% to 29.3%), and 1,687 against 1,615 wins of the same 2,400 games against HeuristicBots, 72 more. In p95 it took 1.38 times as long as today's Hard for offers
and 1.47 times for builds, of at most 1.9.

**Newer candidate** (2026-12-29): the same settings with values taught by the board network, `runs/settings-lesson/best.pt`, passed as well (docs/board_values.md).

**Expert passed its own check** (2026-12-29, `tools/expert_check.py`, `runs/expert_check/result.json`). It is built from Hard's file, so that file changes it too. Each version played
every seat of the same fresh boards against three of the next Hard:

| | Expert from the next Hard | Today's Expert | Lead (95%, boards resampled) |
|---|---|---|---|
| with player trades, 20,000 games each | 25.8% (25.3 to 26.3) | 23.3% | +2.5 points (1.8 to 3.3) |
| without, 8,000 games each | 25.4% (24.8 to 26.1) | 23.1% | +2.3 points (1.3 to 3.4) |

So Expert must be renewed together with Hard: today's Expert would lose to the next Hard. The new one is stronger than the next Hard, but only by a little (an equal player wins 25%).
The trade limit of 9 no longer reaches the model of the rivals' replies inside Expert's search; it keeps their own 8 (`catan/rl/offers.py`).

**The laptop is fast enough** (2026-12-29, `tools/laptop_timing.py`, 30 games, 2,186 decisions): 32.7 ms for offers and 37.8 ms for builds in p95, of 45 allowed. Today's Hard took 20.9 and 24.6 ms
in the same run. `--pack` writes a folder with everything the test needs, which the laptop copies and runs.

**Installed** the same evening: `checkpoints/v12a-taught` is first in `HARD_ORDER`, so Hard, Expert and the coach use it. `checkpoints/v11a-offers` stays, because the tools measure against it.

How speed was judged: two rounds and offers3 both cost time. `tools/settings_timing.py` compares today's Hard with all winners and with versions
without one or both of those, on the PC. Fixed before it ran: more than 1.9 times today's Hard in p95, for offers or for builds, is too slow. That is an estimate until the laptop has timed it.
A version that leaves out a winner needs its own confirmation on new boards.

## Size
With about 200,000 games the standard error of one effect should be near 0.1 points of win chance.

`tests/settings_screen`: today's levels play exactly like today's Hard, every setting reaches the bot, and planted effects are found.
