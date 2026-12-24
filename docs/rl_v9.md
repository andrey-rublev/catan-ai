# v9 trades-on expert iteration

**Run the joint policy and value experiment.** The overall loss gap is inconclusive. Reply calibration is worse than the published overall reference and refitting changed real negotiation and build choices. The trunk refit moved more decisions than the linear head alone. There is no demonstrated strength gain. Leave Hard installed and decide on a single fresh confirmation.

## What the value network sees

I verified tensor equality between v6a-trader and generation 91. The trades-off row below comes from the generation 130 holdout in [the v7 audit](rl_v7.md), with 1,120 games. That teacher sometimes used raw play. The trades-on sample uses the released selective TradeBot and room opening filter on every turn, four identical seats per board. The two sets differ in decision mix, game length and search budget. The comparison cannot isolate trading causally.

I collected 384 fit games and 192 separate test games. Each non-forced decision counts once. The target is the acting seat's eventual win. ECE is count-weighted absolute calibration error in ten equal probability bins. Brackets give 95% percentile intervals from 2,000 whole-game resamples, shared across models. The published reference is a point estimate. ECE is upward biased on sparse bins, including bootstrap samples.

| Test decisions | Rows | Predicted / won % | v6a win MSE [95%] | ECE pp [95%] |
|---|---:|---:|---:|---:|
| Published trades off | 205,414 | 28.08 / 28.73 | .15153 | 1.61 |
| Trades on, all | 57,577 | 26.14 / 26.86 | .15590 [.14829, .16333] | 1.64 [1.33, 3.05] |
| No trade available | 17,346 | 26.26 / 27.63 | .16657 [.15946, .17405] | 1.68 [1.14, 2.86] |
| Offer available | 28,038 | 26.72 / 26.14 | .15015 [.14129, .15844] | 2.19 [1.54, 3.44] |
| Actually proposed (subset) | 6,130 | 19.73 / 19.48 | .13382 [.12145, .14579] | 2.51 [1.86, 4.40] |
| Payable reply | 10,282 | 25.89 / 29.12 | .15850 [.14955, .16749] | 4.28 [3.23, 5.50] |
| Confirmation | 1,911 | 17.73 / 18.32 | .12956 [.11513, .14368] | 3.46 [2.44, 5.73] |
| Reply + confirmation | 12,193 | 24.61 / 27.43 | .15396 [.14525, .16198] | 3.97 [3.05, 4.98] |

These are predictions at the real decision roots using the legacy observation. The network cannot see pending terms. Proposals use heuristic prospects after the ordinary planner. Only replies and confirmations call paired trade search. All 12,193 pending decisions above passed the query filter.

### Refit and sensitivity

Each fit starts at v6a, one shuffled pass of Adam over 115,071 training rows, batch 1,024, terminal win MSE alone. Head fits the linear value readout at 1e-4. Full unfreezes the entire model at 1e-5. The value objective updates the trunk and readout, leaving policy-only parameters without gradients. This isolates changes from the win objective. No search imitation was used in this probe.

| Test decisions | Head ΔMSE [95%] | Full ΔMSE [95%] | Head / full ECE pp |
|---|---:|---:|---:|
| All | +.00001 [−.00042, +.00045] | −.00030 [−.00148, +.00089] | 1.49 / 1.44 |
| Offer available | +.00006 [−.00031, +.00044] | +.00026 [−.00098, +.00154] | 2.21 / 2.12 |
| Actually proposed | −.00006 [−.00043, +.00033] | −.00045 [−.00139, +.00050] | 2.92 / 2.98 |
| Reply | −.00030 [−.00075, +.00017] | −.00109 [−.00261, +.00035] | 3.91 / 3.53 |
| Confirmation | −.00035 [−.00082, +.00008] | −.00049 [−.00149, +.00050] | 3.71 / 3.47 |
| Pending combined | −.00031 [−.00072, +.00011] | −.00099 [−.00233, +.00032] | 3.63 / 3.38 |

On the first 36 test games I also captured the actual batched value queries. For each decision I averaged the six simulated actor values on the champion's chosen branch, including exact terminal scores. I rescored those same leaves with each refit. Accept assumes execution even if the owner later cancels. These are forecasts compared with the real game outcome. Unplayed counterfactuals have no observed winner, so this cannot validate the estimated exchange advantage directly.

| Chosen branch | N | MSE [95%] | ECE pp [95%] | Head / full ΔMSE | Head / full ECE pp |
|---|---:|---:|---:|---:|---:|
| Reply | 2,002 | .13912 [.11863, .15964] | 5.16 [2.90, 9.76] | −.00043 / −.00055 | 5.12 / 4.75 |
| Confirmation | 359 | .11811 [.09293, .14443] | 7.05 [4.72, 11.04] | −.00030 / −.00055 | 7.34 / 4.98 |

Replaying the same champion actions keeps both refits on identical positions. Count proposal changes by terms or whether to offer. Build covers all ordinary champion moves, including setup, passes and changes into offers. These groups can overlap.

| Decision | Eligible | Changed by head | Changed by full |
|---|---:|---:|---:|
| Offer | 5,024 | 2 (0.04%) | 11 (0.22%) |
| Reply | 2,002 | 25 (1.25%) | 55 (2.75%) |
| Confirm | 359 | 4 (1.11%) | 11 (3.06%) |
| Build | 7,122 | 26 (0.37%) | 111 (1.56%) |

All paired MSE intervals include zero. The larger pending calibration errors and the decision changes justify a controlled experiment, with natural sampling and ordinary policy supervision to limit drift. A change in the wrong direction also counts as a flip. Full estimates and paired bootstrap intervals are in `runs/v9-probe/audit.json`.

## Learner and recovery

- Four equal seats use the current EMA with trading enabled and room moves. The ordinary teacher is v7 scored search at serving scale, one balanced opening and five adaptive samples. The same selective negotiator may override it. Use only the acting public view and own cards. Simulations retain the released planner's local deterministic seeds. Only engine steps consume live entropy.
- All non-forced room decisions get terminal win labels. For an executed, searched ordinary move use the relative search distribution and, where scored, half its root value and half the terminal win. For an actual proposal, pending reply, confirmation or a forced ordinary fallback among offers, discard any fallback score and policy target. Zero policy mass, a finite dummy mask and the v7 unsearched flag keep negotiation rows out of cross-entropy. The auxiliary margin uses visible final scores only, scaled by ten with loss weight 0.1.
- Reuse the v7 learner, 512x4 legacy architecture, batch 1,024, Adam warmup over 150 steps, peak 1e-4, cosine to 2e-5 by 350,000, gradient clip 1, EMA .995. Sample each fresh generation plus up to five older generation equivalents from the latest twelve. Training checkpoints hold the EMA, raw learner, optimizer, auxiliary head and step. Frozen serving files keep only EMA weights, model and planner metadata, update and selective trade flag.
- Every eighth generation play up to 1,200 games against three champion traders. Round down to full rotations using 17% of the interval's training time divided by the slowest per-game cost of the last three checks. The initial estimate is .27 seconds per game at 28 workers. At the forecast rate checks use about 7-8% of active time. A sudden slowdown can overrun the estimate. Roll back if the Wilson upper bound is below 25% (270 wins or fewer at 1,200). Restore the previous retained learner and replay window, or the start. Always advance seeds.
- Start one instance. Restart the same command after interruption. The manifest binds both input hashes, settings and Python sources. Atomic progress commits a generation before CSV repair and pruning. An interrupted generation repeats on the same seeds. Active time excludes downtime and discarded work. CSV columns are generation, champion (teacher), pre_wins, skipped, raw_rate, wins, accepted and elapsed. The two unused v7 fields stay blank.
- Freeze up to three distinct recipes before screening. Use last EMA, a tensor mean of up to three recent retained checks and the current EMA (unique generations), and highest retained check rate with latest breaking ties. If drift restored generation zero with no surviving learner, stop without promotion. Screen on 800 games each versus three champions, distinct boards. Most wins advances, earliest listed wins ties. Commit selected.pt and SHA-256 before any confirmation. A restart reuses completed screens and atomic board records. A partial timing batch repeats in full.
- Confirm once. Rotate through all four seats per board. Require at least 1,259 wins in 4,800 games versus three champions (nominal 95% Wilson lower bound above 25%, rotations may correlate). Against three heuristics require at least the champion's wins minus 24 on the same 2,400 games. After the match pool exits, use one pinned core over 20 games against heuristics. Trade and build p95 must each be strictly below 50 ms. Both cover non-forced calls, trade when negotiation is available and build with no pending offer, including overlap. Only a production pass copies the verified selection to best.pt inside the run. Nothing is installed.

| Purpose | First seed |
|---|---:|
| Probe training / holdout | 1,400,000,000,000 / 1,400,001,000,000 |
| Probe shared shuffle / paired bootstrap | 1,400,002,000,000 / 1,400,003,000,000 |
| Self-play / periodic checks | 1,410,000,000,000 / 1,420,000,000,000 |
| Replay sample / learner | 1,430,000,000,000 / 1,440,000,000,000 |
| Screens | 1,450,000,000,000 |
| Head / paired heuristics / timing | 1,460,000,000,000 / 1,461,000,000,000 / 1,462,000,000,000 |

Advance one million per generation or screening slot, reserving up to 10,000 generations. Smoke adds 100 billion to runner seeds. Its control intentionally repeats those seeds.

## PC handoff

After v8a exits, the only required checkpoint for this launcher is `checkpoints\v6a-trader\best.pt`, SHA-256 `c0ce3b8f2ac05c8c6056a59b01fedff3fa9baafa81d36f1ee34601dc49fc4e6b`. Both arguments default to that pair. If v7a-trader wins before launch, substitute the new checkpoint path and its verified gate SHA-256 independently for either pair. A different start and champion require both files. No replay, portable export or v8 settings are required. Use the existing CUDA environment.

Exact contents of `runs\run-v9a.cmd` on the PC, documented only.

~~~bat
@echo off
cd /d "%USERPROFILE%\Downloads\GitHub\catan-ai" || exit /b 1
if exist runs\v9a\summary.json exit /b 0
if not exist runs\v9a mkdir runs\v9a
set "MODEL=checkpoints\v6a-trader\best.pt"
set "SHA=c0ce3b8f2ac05c8c6056a59b01fedff3fa9baafa81d36f1ee34601dc49fc4e6b"
.venv\Scripts\python.exe -u -m catan.rl.v9 --run v9a --start "%MODEL%" %SHA% --champion "%MODEL%" %SHA% --device cuda --workers 28 --hours 20 >> runs\v9a\train.log 2>&1
exit /b %errorlevel%
~~~

The six-worker probe took 675.09 s for 576 games (0.853 games/s, including recording). Scaling to 28 workers at 60-80% efficiency gives 2.39-3.19 self-play games/s. Use the v8 match projection of 3.64-4.86 games/s and allow 25-45 s per generation for roughly 2,000 steady-state GPU updates. The runner reserves 110% of a recent slow generation, upcoming check and remaining matches plus 120 s for timing and overhead. At constant assumed rates, expect **123-170 generations** of 1,120 games, **137,760-190,400 training games** and about **168k-228k total games** including 12,000 screen and confirmation games and periodic checks. This is a planning estimate for 20 active hours.

## Laptop verification

From the repository root in PowerShell with the existing venv, use the following commands. Probe collection reuses completed traces.

~~~powershell
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
.venv\Scripts\python.exe -u -m catan.rl.v9_probe
.venv\Scripts\python.exe -u -m catan.rl.v9_audit
.venv\Scripts\python.exe -u -m catan.rl.v9_smoke
$env:TEMP = (New-Item -ItemType Directory -Force runs/v9-tests).FullName
$env:TMP = $env:TEMP
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/rl_v9
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
~~~

One full holdout replay (test seed +100) matched all 316 non-forced actions and observations through the scored teacher with unchanged live RNG. The three-worker CPU smoke interrupted after generation one before CSV replacement. After restart, the two generations in runs/v9-smoke and runs/v9-smoke-control matched exactly for training tensors, optimizer, steps, frozen hashes, check and screen wins and confirmation board winners. Selection SHA-256 was `257395b654499e3427e021ffeeb2b4c8b0f5e41504cab713873259cab26e3f7e`. The resumed run collected six games in 12.68 s of play (1,610 decisions, 483 negotiation actions, 924 policy targets, 635 scored roots). Pinned trade/build p95 was 16.08/21.35 ms on just two timing games. Timing varies. Smoke cannot pass and neither folder received best.pt.

The four v9 tests passed in 12.33 s. The full suite finished with 432 passed, five skipped and one Starlette TestClient deprecation warning in 341.19 s. No extra pytest options were injected.

CUDA determinism and throughput, a physical reboot, real drift recovery, production screening, confirmation, PC latency and playing strength remain unverified. No production boards were used. The PC was not contacted.

## Result of the PC run

v9a finished on 2026-12-24 after 295 generations, 36 accepted, and **missed** its confirmation against three v7a-trader: 1251/4800 = 26.06% (95% Wilson
24.84-27.32%, the lower bound had to exceed 25%). It won 55.04% against heuristics, v7a-trader 54.13% on the same boards. p95 was 12.6 ms for trades and
19.9 ms for builds. Nothing was saved to `best.pt`, so the gate against v7a-turns was skipped and nothing is installed.
