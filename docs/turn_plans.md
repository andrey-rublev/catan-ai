# Whole-turn plans

Measured 2026-12-23 with v7a-trader, trades on. **Status: promising, too slow, not installed.** The Hard AI is unchanged.

**The planner often misses better whole turns. Choosing among them won 30.25% against three Hard AIs in a screen (400 games),
but it takes 305 ms at p95, and the release gate allows 50 ms. A version close to that limit won nothing.**

## 1. Headroom probe: passed

`tools/turn_plan_probe.py`, 128 fresh self-play games (seeds from 2,400,000,000,000), 761 positions, each the first
non-forced main-phase decision of a turn. This is fewer than the 1,000 planned. The pass rule was fixed in the file before the run.

`catan/rl/turn_plans.py` lists the distinct positions reachable in up to 4 actions: bank trades, builds, development cards, Year of
Plenty and Road Building. Knights and Monopoly are left out because their results depend on hidden hands. The median turn has 16 plans;
64 positions hit the cap of 400. The champion's own evaluator picks a plan. That plan is then compared with the champion's whole turn on
fresh worlds, and in 400 paired playouts to the end of the game by HeuristicBots.

Gain in win points per seat and game (gain per turn x 13.08 turns), 95% intervals clustered by game:

| Choice | Champion's evaluator, fresh worlds | Playouts to the end |
| --- | ---: | ---: |
| Plan, only when it leads by over 2 standard errors (primary) | +15.9 +- 3.1 | **+11.1 +- 4.9** |
| Best plan always | +14.3 +- 3.2 | +7.9 +- 5.3 |
| Champion with four times the samples | -0.1 +- 1.6 | -0.1 +- 2.8 |

- The gain comes from considering other turns. More samples of the same candidates give nothing.
- The primary rule changes 37.6% of these turns. In 246 of 286 cases the first action differs, so the usual loss is a move that never
  reached the planner's shortlist.
- Leads under half a point were worth nothing in playouts. Leads over 4 points were worth 7.0 +- 3.4 points per turn.
- The per-game figure assumes that gains add up over turns, that no player trades happen in the turn, and that HeuristicBots play on.
  Treat it as evidence of headroom, not as a forecast.

## 2. Opt-in search: strength needs the larger budget

`TurnSearch` in `catan/rl/search.py` runs the usual planner first. It then lists plans, shortlists them with one network pass, and compares
the survivors with the usual choice on paired worlds in two stages. It switches only on a clear lead. Wins and blocks found
by the tactics code are never overridden. It is off by default, and older checkpoints load exactly as before.

Screen with `tools/turn_plan_match.py`: one planning seat against three Hard AIs, 100 boards x 4 seats, seeds from
2,410,000,000,000. A seat with no advantage wins 25%.

| Budget | Plans listed / kept | Worlds, first + final | Wins | 95% Wilson |
| --- | ---: | ---: | ---: | ---: |
| tiny | 60 / 4 | 3 + 6 | 98/400 = 24.50% | 20.5-28.9% |
| large | 400 / 10 | 8 + 32 | 121/400 = 30.25% | 26.0-34.9% |

Large beat tiny by 5.75 +- 5.1 points on the same boards. These are screening seeds and the better of two settings, so expect a smaller
number on fresh seeds. A `small` budget (the class defaults) exists but has only been played for 28 games.

Laptop time per non-forced decision outside setup, one thread. Tiny was timed on 6 games, large on 3:

| | Mean | p95 | Maximum |
| --- | ---: | ---: | ---: |
| Hard AI | 7 ms | 21-23 ms | 53-77 ms |
| tiny | 23 ms | 70 ms | 139 ms |
| large | 96 ms | 305 ms | 634 ms |

## Next

1. **Make it faster.** The 50 ms limit stays: it was set before this result. No single hotspot dominates the profile. The network passes, HeuristicBot's
   choices, road bookkeeping, public views and world copies share the time. Options: drop plans early with sequential tests, reuse worlds and leaves
   across plans, skip the search when one plan dominates, and remember the rest of a chosen plan instead of searching again after each action.
2. **Or teach it to the network.** Use large turn plans as the teacher for v11, so the policy's shortlist contains these first moves. Most of the
   gain is in moves the shortlist never sees, and serving would stay as fast as today.
3. Freeze the result, then run the release gate on fresh seeds. The gate must first accept search settings other than v8's.

## Reproduce

```powershell
.venv\Scripts\python.exe tools/turn_plan_probe.py --out runs/turn_plans/probe.jsonl
.venv\Scripts\python.exe tools/turn_plan_match.py --budgets tiny,large --boards 100 --out runs/turn_plans/screen.jsonl
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/turn_plans
```
