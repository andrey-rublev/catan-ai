# Whole-turn plans

**The `fast` budget passed its release gate on 2026-12-23 and was installed as `v7a-turns`,
the Hard AI until 2026-12-25. Its successor, [v11a-turns](serve_values.md), uses the same search.** It is v7a-trader with unchanged
weights and trade rules, plus the search described here. "Hard AI" and "champion" below still mean v7a-trader.

| Gate (`runs/turns-v7a-r2`, seeds from 2,440,000,000,000, now spent) | Wins | Rate | 95% Wilson |
| --- | ---: | ---: | ---: |
| v7a-turns vs three v7a-traders | 1,330/4,800 | **27.71%** | 26.46-28.99% |
| v7a-turns vs three heuristics | 1,357/2,400 | 56.54% | 54.55-58.51% |
| v7a-trader vs three heuristics, same boards | 1,305/2,400 | 54.38% | 52.38-56.36% |

p95 on one pinned laptop core: 42.3 ms for trades and 48.1 ms for builds; the limit is 50. The win totals were recounted from the 1,800 board files.
The checkpoint SHA-256 is `a2d7f88906948c2400b28895d84bf6f4f73ca751e157ad1e292107e820454f35`.

Sections 1 and 2 are the first version, before the speed work in section 3.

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
number on fresh seeds. This table used one halving round and its times predate section 3, so it cannot be reproduced exactly with the current code.

Laptop time per non-forced decision outside setup, one thread. Tiny was timed on 6 games, large on 3:

| | Mean | p95 | Maximum |
| --- | ---: | ---: | ---: |
| Hard AI | 7 ms | 21-23 ms | 53-77 ms |
| tiny | 23 ms | 70 ms | 139 ms |
| large | 96 ms | 305 ms | 634 ms |

## 3. Fast enough

**Same decisions, less work.** Rollouts used to build a full public view and list all legal moves for every simulated move, and every copied
game rebuilt its board index. `catan/rl/fast_rollout.py` makes HeuristicBot's choice straight from the engine's indices, and copies now copy
the index. Tests compare it with HeuristicBot on every decision of 40 games with random moves mixed in. On 301 positions, Hard chose the same
move every time, and its p95 fell from 24.7 to about 14 ms (setup excluded).

**A better split of the budget.** `tools/turn_plan_budgets.py` lets every budget decide on the same positions, then rescores the chosen turns
on 64 fresh worlds. Here on 589 positions from 42 games, by the champion's own evaluator:

| Listed / kept / worlds per round / final / errors | Gain, win points per 100 decisions | Against `large`, paired |
| --- | ---: | ---: |
| 80 / 8 / 3 / 10 / 1 | +130.0 | -32.5 +- 14.0 |
| 100 / 6 / 3 / 12 / 1 | +131.2 | -31.3 +- 14.8 |
| **150 / 8 / 3 / 12 / 1 (`fast`)** | **+150.7** | **-11.8 +- 5.6** |
| 150 / 8 / 4 / 16 / 1.5 | +149.8 | -12.8 +- 6.6 |
| 400 / 10 / 8 / 32 / 1.5 (`large`) | +162.6 | 0 |

Listing more turns matters more than sampling them longer. `fast` keeps 93% of the gain of `large` for 46% of its time. Plans are now
halved in rounds until two are left, and the search stops early when no plan is likely to catch the usual choice.

**Screen.** `fast` was frozen (`docs/turn_plans.json`) before its first game, then played 300 new boards x 4 seats from seed 2,430,000,000,000:
339/1200 = 28.25%, 95% Wilson 25.8-30.9%. Later speed changes replayed 72 of these games with identical results.

**Time**, measured the gate's way (one pinned core, against HeuristicBots, setup included), p95 per build decision:

| | 10 games | 20 other games | 20 more |
| --- | ---: | ---: | ---: |
| Hard AI | 13 ms | | |
| `fast` | 47 ms | 47 ms | 48 ms |

- The margin is small. The slowest 3.6% of decisions are the 77-190 ms opening placements, which this work does not touch, so p95 falls among the
  slowest whole-turn searches (about 45-57 ms). A faster opening search would give no margin unless it got below 50 ms itself.
- Without pinning, the same laptop reads about 70 ms. Compare only pinned numbers.

## The first gate run crashed

`runs/turns-v7a` stopped with 1,798 of 1,800 boards saved: `Illegal action 1 in phase FREE_ROAD`. Plans are listed in one hidden world. There,
buying a card, playing Road Building and placing one road can win if the card is a point. In other worlds nobody has won and the second free road
is still owed, so passing is illegal. `play` now leaves such a turn open and the rollout bot places the road. Only comparisons that used to crash change.
Both missing boards now finish, and a test covers the case.

The gate refuses changed code, so it was restarted from zero as `runs/turns-v7a-r2` with the same rule and seeds. The first run's wins were
never added up. Its boards should reappear unchanged; the first 26 did.

## Next

Use large turn plans as the teacher for v11, so the policy's shortlist contains these first moves.

The probe, budget and match tools always load v7a-trader, the model without turn plans, so these measurements stay repeatable.

## Reproduce

```powershell
.venv\Scripts\python.exe tools/turn_plan_probe.py --out runs/turn_plans/probe.jsonl
.venv\Scripts\python.exe tools/turn_plan_budgets.py --games 42 --step 8
.venv\Scripts\python.exe tools/turn_plan_match.py --budgets fast --boards 300 --seed 2430000000000 --out runs/turn_plans/fast.jsonl
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/turn_plans
```
