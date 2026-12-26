# Finish the finalists

[Task 60](../tasks/60_terminal_plans.md) fixes the rules and records two budget reductions made on timing alone.
The candidate is an opt-in wrapper in [next59_search.py](../tools/next59_search.py).
**Missed, 2026-12-26.** Against three of the new Hard AI (v11a-both), with the finishes added to Hard's own `deep` budget, it won 1,196 of 4,800 games,
24.92% (95% 23.71-26.16%, needed 1,272). It had passed both early checks: +1.47 wins per 100 games in paired finishes, and 313 of 1,200 in the screen.
HeuristicBots judged those finishes as well as playing them, which probably explains why the gain did not carry over; that was not tested. Seeds from 2,641, 2,642 and 2,650 billion are spent.

## Why this experiment

- **Expert imitation.** The main policy ranks single moves. The full-plan shortlist uses the value network on reached positions, and the native continuation uses HeuristicBot. Teaching the first network would miss both of those paths. The earlier [teacher experiment](turn_teacher.md) mostly helped when whole-turn search was disabled.
- **More efficient search.** Hard already halves plans with paired deals, keeps previous samples and merges identical continuations. Reusing a plan across decisions is tempting, but an offer, purchase or theft can change the information available. Replaying a cached line can also miss a tactical win. Keep the existing early rounds.
- **Infer hidden cards.** The public bank and hand sizes constrain the aggregate. A history of production, spending and declined trades could narrow individual hands, but refusal also reflects the leader and trade settings. This would need a consistent public history during both serving and evaluation, and a way to feed conditional deals into the fast sampler.
- **Use game results for the last comparison.** Both [larger searches](deep_turns.md) and [post-opening play](weak_spots.md) justify spending effort here. The two remaining plans already compete with a single-move fallback. Near the finish the native simulator can often resolve that comparison without extrapolating the race from one round. This changes the evidence used to choose a move without replacing either network.

## What changes in play

The planner takes the named model's opening, move ranking, value weights, trade policy and tactical checks. Its own budget lists 200 positions, keeps eight, halves on four shared worlds per round and normally adds 16 worlds for the final. With six own points or seven visible points anywhere, the final adds 12 one-round worlds and separately plays **32 deals to game over**. For each surviving plan it measures the paired difference from the fallback. It mixes the two means with finish weight w and combines the independent standard errors in quadrature after weighting. The checkpoint's absolute and standard-error thresholds still apply. Only the first action is played. The negotiator may intervene and the bot plans again on its next decision.

In [next59.py](../tools/next59.py) the PC learns one parameter by choosing among w = 0.25, 0.50 and 0.75 on finished games. There is no network training or GPU requirement. The tuning and smoke results never count towards the deciding match.

## Laptop probe

On each fast v11a-turns self-play board, trades enabled, take the first eligible non-forced ordinary decision of each late turn. Compare w = 0.5 with a value-only final on the same shortlist. When the first moves differ, replay both lines on 256 **fresh** paired deals to completion. Share dice and theft streams within a pair. A plan passes after its actions. For the single-move fallback HeuristicBot continues immediately. There are no player trades in these branches. A turn-limit draw contributes zero wins. No value prediction enters the outcome count.

| Plan limit | First seed | Boards | Eligible turns | Finals | First moves changed | Extra wins per 100 seat-games, 95% by board |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 400, original | 2640000000000 | 48 | 728 | 410 | 123 | +1.45 [0.71, 2.19] |
| **200, final** | 2645000000000 | 48 | 738 | 488 | 118 | **+0.99 [0.20, 1.78]** |

The final sample gained 487 wins over 30,208 paired finishes. For each board sum the win differences, divide by 256 and by four seats, counting unchanged decisions as zero. The interval is the mean plus or minus 1.96 sample standard errors across 48 independent board totals. Both samples met the positive-mean rule in under five minutes each. Records are in `runs/next59/probe` and `runs/next59/probe-200`. The 250-plan timing trial never measured strength.

These figures assume turn gains add. The branches commit to whole lines while the served bot reconsiders, and the same heuristic style both informs and judges the finish component. The probe isolates a final comparison. It cannot show whether the smaller budget gives up too much against `huge`. The independent Hard screen and fresh match address those risks.

## Time on the laptop

Twenty uncached games per row against three HeuristicBots, focal seat rotates. Single pinned core, below-normal priority, one math thread. Count non-forced decisions offering trade actions as trades and non-forced decisions without a pending offer as builds, including setup. These categories overlap. Timing used w = 0.5.

| Plans / kept / halving | First seed | Trade p95 ms | Build p95 ms |
| --- | ---: | ---: | ---: |
| 400 / 16 / 12 | 2644000000000 | 69.6 | 78.7 |
| 400 / 16 / 12 | 2644000002000 | 55.6 | 63.4 |
| 250 / 10 / 6 | 2644000003000 | 32.0 | 43.5 |
| 250 / 10 / 6 | 2644000004000 | 46.1 | 55.3 |
| 200 / 8 / 4 | 2644000005000 | 27.6 | 40.0 |
| **200 / 8 / 4** | **2644000006000** | **24.9** | **37.0** |

The first sample used the default first allowed core. Subsequent samples used logical CPU 2 because CPU 0 was busy. Background load varied considerably. The last batch covered 1,111 trades and 1,230 builds (`runs/next59/timing-200/result.json`). The release gate must still measure both p95s below 50 ms with the selected weight. A separate six-game timing diagnostic started at 2644000001000.

## PC run

From the repository root in PowerShell, after confirming the champion. This command assumes today's v11a-turns with its fast budget.

```powershell
.venv\Scripts\python.exe -m tools.next59 run --champion checkpoints/v11a-turns/best.pt --budget fast --workers 28
```

If the installed champion has changed, supply its actual path and set `--budget huge` when appropriate **before the first run**. The tool supports fast, large and huge, with a trading two-network TurnSearch checkpoint (.pt or portable .npz with its JSON). It needs the matching compiled library already present. The run converts a .pt input to `runs/next59/run/champion.npz` and its manifest. Allow **64 MiB** free, including a roughly 17 MB portable export and 1,756 small board files. Budget **about 0.5–1.5 hours** if all stages run, longer under load or with huge. This estimates roughly 1.2–3.5 completed games per second across 28 CPU workers from laptop game costs and prior native match times. PC throughput is unmeasured.

1. Fit on 256 champion self-play boards from 2641000000000. Take the largest estimated mean, ties to the smaller weight. Stop if its lower endpoint is at or below zero. This interval is optimistic after selection.
2. Play 300 new boards × four seats from 2642000000000 against three copies of the named Hard. Stop below 306/1,200. Never switch weights after this screen.
3. Play 1,200 new boards × four seats **from 2650000000000**. Require at least 1,272 wins out of 4,800 and a two-sided 95% Wilson lower bound strictly above 25%. Report the board interval separately. Both stages use player trades and the full game engine.

Run one invocation at a time. Repeat the same command after interruption. `rule.json` pins the model, budget, source and library digests, runtime versions and seeds. Atomic per-board files preserve completed rotations. A missing board is replayed in full. Changed inputs are refused. Read `selection.json`, `screen.json`, `match.json` as reached, and `result.json` for the verdict. A statistical stop is a normal exit with `passed: false`. The candidate is the checkpoint plus wrapper and selected weight. There is no standalone candidate checkpoint, automatic gate, serving change or install.

## Verification

```powershell
.venv\Scripts\python.exe -m tools.next59 smoke --champion checkpoints/v11a-turns/best.pt --budget fast --workers 2
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/next59
```

The initial eight-game-per-stage smoke took 132 seconds under load. The final smoke took **25.8 seconds** including export. It uses two fit boards and two single-seat games per later stage, covers all seats and always returns a non-passing result. Repeating it preserved all six board hashes and timestamps and the final result hash in `runs/next59/smoke-v2`. Ten focused tests passed in 1.14 seconds. The recorded probes and timings predate the smoke-only change to the runner, so their original code locks prevent replay under the edited runner. The search code was unchanged.

The production board routine reproduced all four winners of smoke board 2643000001000. Against three HeuristicBots on board 2643000100000 the opponent wrapper matched the release gate's bot on all 135 fast and 147 huge decisions, using the app's Expert settings for huge.

The full suite passed with 571 passed, 6 skipped and one Starlette deprecation warning in 830 seconds. Collection preceded the final smoke-rotation test. The separate 10-test run includes it.

No PC contact, production seed use, release gate, library rebuild or installation. Full-scale throughput, an abrupt power failure, the selected weight, strength against either champion and final release latency remain unverified.
