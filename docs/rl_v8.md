# v8 paired self-play tuning

**Run one joint SPSA experiment.** Keep the v6a-trader weights fixed. Optimize ten serving settings directly on game outcomes, with player trading and the room opening filter on throughout. Leave the installed champion in place. The laptop results below measure feasibility and parity. Only a new production confirmation can establish strength.

## PC handoff

After v7a exits, use a single process in the updated repository. The only required checkpoint is `checkpoints\v6a-trader\best.pt`, SHA-256 `c0ce3b8f2ac05c8c6056a59b01fedff3fa9baafa81d36f1ee34601dc49fc4e6b`. The runner verifies the digest and serving preset and exports its own NumPy weights. The existing Python environment needs the repo and RL dependencies. Windows workers use one BLAS thread each. Torch loads on CPU in the parent. The RTX 3060 is idle.

Exact contents of `runs\run-v8a.cmd` on the PC, documented here only.

~~~bat
@echo off
cd /d "%USERPROFILE%\Downloads\GitHub\catan-ai" || exit /b 1
if exist runs\v8a\summary.json exit /b 0
if not exist runs\v8a mkdir runs\v8a
.venv\Scripts\python.exe -u -m catan.rl.v8 --run v8a --hours 20 --workers 28 >> runs\v8a\train.log 2>&1
exit /b %errorlevel%
~~~

Restart the same command after a reboot with the same source, configuration and checkpoint. Do not launch a second instance or reuse these production seeds as fresh evidence.

## Action sensitivity

Each coordinate is linear. The center starts at zero in normalized units. The table lists the actual champion value, one initial step, and the full safety bounds including probes (two steps either side). Center updates stay within **one** step. Integer counts and VP thresholds round to the nearest integer. Changes compare the two single-coordinate perturbations on the identical champion trajectory. All other settings stay at their released values. Use the ten rows marked yes.

| Setting and unit | Base | Step | Bounds | Different / eligible | Tune |
|---|---:|---:|---|---:|---|
| margin, reply win probability | .012 | .009 | −.006 to .030 | 126/757 | yes |
| risk, proposer gain weight | .55 | .27 | .01 to 1.09 | 12/757 | yes |
| danger, extra rival weight per VP behind | .15 | .075 | 0 to .30 | 2/757 | |
| allowance, confirmation win probability | .018 | .012 | −.006 to .042 | 25/757 | yes |
| partner, accepter gain weight | .35 | .175 | 0 to .70 | 11/757 | |
| deficit, confirmation probability penalty per VP | .004 | .002 | 0 to .008 | 2/757 | |
| worlds, paired samples | 6 | 1 | 4 to 8 | 37/757 | |
| limit, rival visible VP veto | 8 | 1 | 6 to 10 | 9/757 | |
| floor, expected offer score | .35 | .175 | 0 to .70 | 71/1,681 | yes |
| retry, extra floor per previous offer | .50 | .25 | 0 to 1 | 56/1,681 | yes |
| income, score per pip difference | .10 | .10 | −.10 to .30 | 63/1,681 | yes |
| dev, development purchase score | 5 | 2 | 1 to 9 | 55/1,681 | yes |
| road, road completion score | 2 | 1 | 0 to 4 | 85/1,681 | yes |
| prior, planner probability bonus weight | .08 | .035 | .01 to .15 | 70/2,638 | yes |
| temperature, masked logits divisor | 1 | .30 | .4 to 1.6 | 50/2,734 | yes |
| close_gap, adaptive score tolerance | .045 | .020 | .005 to .085 | 6/2,638 | |
| draft_weight, setup bonus multiplier | .008 | .004 | 0 to .016 | 14/96 | |
| defense_vp, threat threshold | 8 | 1 | 6 to 10 | 6/2,638 | |

On 12 complete four-champion games from 1,200,000,000,000, **4,939/4,939** v8 center actions matched the released selective TradeBot, including 3,491 non-forced calls. No comparison consumed live entropy. The denominators cover all non-forced pending choices, proposal opportunities, ordinary decisions excluding setup settlements, all ordinary decisions or setup settlements respectively. A reply-only parameter can thus never change some of its denominator. For trade-only probes the ordinary fallback is shared. For planner probes we compare the final decision including any trade override.

None was completely inert. Drop the rare deficit adjustments, defense and close gap, keep the reply rival weight over the less active confirmation weight, and avoid discrete sample and veto jumps. Changes from world count can reflect changed sampling noise alone. Hold the setup multiplier fixed given the small setup sample and earlier joint screen. The active set still changes setup via temperature. Keep top three policy moves plus heuristic, five adaptive samples, one round, five proposed terms, 12 acceptance allocations, equal-size offers and all other selective rules fixed. No extra simulations are enabled. The v8 code reuses TradeBot dispatch, JointSearch, paired public worlds, offer prospects, heuristic goals, room moves and the CPU export. The adjustable arithmetic lives in `v8_policy.py` because the released scores are hard-coded. An unmodified opponent explicitly gets `trade_search="selective"`. Calling the league player's ordinary trades-on builder alone would omit that flag.

## Optimizer and power

Draw one independent sign per coordinate from a generator keyed by update index. For zero-based index i, use a = 2 / (1 + i/100)^.602 and c = 1 / (1 + i/100)^.101. Play centers displaced by ±c times the sign vector. Every board has all six two-seat subsets as plus, each seat on each side three times. Each of 84 boards gets six separate engines with identical initial seeds. Cache decisions only within one board by bot, acting public view including own cards and legal tuple. Only the engine advances live entropy. Score plus wins as 1, draws as ½ and losses as 0. Add (a/c) × (mean score − .5) × signs to the center and clip to [−1, 1]. This is the two-sided difference divided by 2c, with the gain absorbing the conversion to strength. Average the post-update centers from the latter half.

The synthetic experiment repeats each design 512 times with seed 41. At each step it draws 504 binomial outcomes. The 54 pilot boards had a mean squared departure of 1.33 plus wins from three, compared with 1.50 for independent fair games. Binomial noise is a reasonable first approximation. The synthetic single-seat gain is .002 times the reduction in squared distance to a hidden signed optimum. The 16 coordinates in `v8_spsa.NAMES` have assumed individual headroom of .35, .30, .25, .20, .20, .20, .18, .17, .15, .15, .05, .04, .03, .02, .01 and 0 percentage points before projection. These are hypotheses motivated by small single-rule effects and the earlier five-point gain from replacing negotiation entirely. They are not estimates from the flip counts. Scale these by .25, .6 or 1. The plus team wins with probability .5 + 4/3 × (plus gain − minus gain). The factor is the local ratio of two-team to one-seat win sensitivity under proportional seat strengths. Draw a separate 4,800-game confirmation for the averaged center. This models only the head-to-head gate, without screen selection, heuristic or latency tests. Real trade externalities, correlated rotations, interactions and local plateaus may weaken transfer.

The table gives mean true gain in percentage points and the fraction clearing the champion gate at the middle effect size (.6). Columns use 151,200 and 302,400 optimization games respectively.

| Coordinates | Initial gain | 300 updates | 600 updates |
|---:|---:|---:|---:|
| 6 | 2 | .875 / 26.8% | .885 / 29.1% |
| 10 | .5 | 1.009 / 34.6% | 1.175 / 45.5% |
| 10 | 1 | 1.203 / 49.8% | 1.261 / 52.9% |
| **10** | **2** | **1.248 / 53.5%** | **1.265 / 52.1%** |
| 10 | 4 | 1.241 / 51.8% | 1.256 / 52.3% |
| 10 | 2 constant, c = 1 | 1.251 / 52.9% | 1.262 / 52.9% |
| 12 | 2 | 1.220 / 50.2% | 1.236 / 52.1% |
| 16 | 2 | 1.235 / 49.8% | 1.264 / 50.4% |

Choose ten continuous dimensions and the decaying schedule starting at 2. Six leaves substantial gain unused. Extra dimensions added little at the middle effect and increased dispersion, with SD .039 points for 16 versus .012 for ten after 600 updates. Decay tied constant gain at the middle effect and did slightly better in the strong case. Small differences in simulated pass rates are noise. With the chosen schedule, the strong case averaged +2.058 and +2.076 points (89.8% head pass at either budget). The weak case averaged +.494 and +.510 (14.5% and 11.7%). **A half-point improvement is usually undetectable at this gate.** Even the middle effect is a coin flip. Keep the full learning budget together, omit the optional value-head arm and screen a conservative half-step alongside the two averages. There is no evidence yet that the real objective offers even the middle headroom. The actual heuristic and timing requirements can only reduce the pass rate for a fixed candidate.

## Laptop feasibility and PC projection

Six single-thread workers played 324 trades-on games on 54 boards from 1,200,000,000,100. Each 108-game batch used a different simultaneous ±1 perturbation of all 18 settings. Times were 87.64, 94.71 and 95.86 s, **1.16 games/s** combined. The first full 84-board update with the chosen ten coordinates from 1,200,000,001,000 took 387.42 s for 504 games (**1.30 games/s**, plus 242 wins, zero draws). These are feasibility games, excluded from all production updates.

With workers stopped, the pinned audit from 1,200,000,000,300 measured trade p95 **25.53 ms** (1,076 calls) and build p95 **36.07 ms** (1,229 calls) at center. On the next 20 boards, raising paired samples to eight and close gap to .085 while lowering prior to .01 gave **30.97 ms** (1,014) and **41.22 ms** (1,167). This stress combination exceeds the active sample budget. It does not bound every candidate on every machine.

Naive scaling of the full update to 28 workers gives 6.07 games/s. Budget 60–80% of that for contention, tail latency and clock differences, **3.64–4.86 games/s** or roughly **262k–350k games in 20 hours**. This is a planning assumption. The earlier PC gate delivered 2,400/345.62 = 6.94 games/s without player trades, with a different workload. Allow 13,200 games for three screens and all final fields, plus up to 640 per 16 updates. At equal game costs this leaves about 450–615 updates or 227k–310k training games. The runner estimates the next step using eight recent iterations and the last three anchor costs (training speed until the first anchor), adding 10% to the forecast of the next step, any check and remaining matches, plus 120 s for timing and overhead. This is an approximate active-time target. Initialization, history writes and interrupted work are outside the estimate.

Exercising the budget function at constant rates of 3.64 and 4.86 games/s yielded 454 and 615 updates. The corresponding totals were 228,816 and 309,960 training games plus 17,920 and 24,320 anchor games. Checks used about 7.3% of modeled pre-screen time at both speeds.

## Predeclared checks and final decision

Every 16 iterations, rotate the current latter-half average against three untouched v6a-traders. This costs up to 640 games per 8,064 training games, 7.35% at equal speeds. From the second check on, cap the board count using 12% of the last interval's training time divided by the slowest observed seconds per anchor board in the last three checks. This leaves margin below 15% of combined time. Sudden slowdowns can still overrun the estimate. An upper Wilson bound below .25 flags drift. These are monitoring checks only. They never roll back the optimizer or choose a winner.

Freeze up to three distinct settings in order. Use the latter-half mean, halfway from the champion to that mean, and the last-quarter mean. Screen each on 300 new boards with all four focal seats against three champions. Most wins advances, earliest listed breaks ties. Save `selected.json` and commit the selection before confirmation. Its SHA-256 covers the sorted compact JSON of point, decoded parameters, checkpoint digest and code digest, excluding the hash field itself. Verify it on restart.

| Stage | First production seed | Boards |
|---|---:|---:|
| Optimization | 1,000,000,000,000 | 84 per iteration |
| Anchors | 1,020,000,000,000 | up to 160 per check |
| Screens | 1,040,000,000,000 | 300 per candidate |
| Champion confirmation | 1,060,000,000,000 | 1,200 |
| Paired heuristic confirmation | 1,061,000,000,000 | 600 for both policies |
| Pinned timing | 1,062,000,000,000 | 20 |

Use a stride of one million per iteration, check or screen and validate reserved spans through 9,999 iterations. Smoke adds 100 billion. The probe block starts at 1.2 trillion. Earlier documented ranges, including v7 smoke, are below one trillion. Unpublished experiments elsewhere cannot be checked.

Confirm the winner **once**. All three conditions must pass.

1. At least 1,259 wins in 4,800 games against three v6a-traders, giving a two-sided 95% Wilson lower bound strictly above .25. The nominal Wilson calculation treats rotations as independent.
2. At least the control's wins minus 24 in 2,400 games against three trading heuristics. Use identical boards and focal seats for the candidate and v6a-trader. This is an observed one-point tolerance, not a confidence bound.
3. After the pool exits, time uncached complete non-forced candidate calls on one pinned logical CPU against three heuristics. Both p95 values must be strictly below 50 ms. Trade covers proposal opportunities, replies and confirmations. Build covers ordinary decisions with no pending offer, including setup and turns where negotiation can override the planner. The sets overlap. Exclude loading, legal action generation, engine steps and transport.

## Recovery and serving

`v8.json` binds the settings, source digest and normalized Python sources in rl, bots and engine. `progress.json` is the atomic authority. Generation rows include perturbation radius, gain, normalized post-update theta and results. `parameters.json` stores decoded history. The v7 CSV columns are generation, champion, pre_wins, skipped, raw_rate, wins, accepted and elapsed. The two preliminary fields stay blank. Only anchors have wins. Accepted stays false because there are no per-generation promotions. `boards/` records training probes, rotations and anchor data. Resume rebuilds both derived histories, reruns any incomplete generation or screen on its original seeds, reuses completed fields and restores ordered confirmation prefixes saved every 64 boards and at field end. Uncommitted work and downtime are excluded. `summary.json` records screens, selection, both heuristic results, champion result, timing, pass flag and any checkpoint. Nothing is installed.

The released loader accepts only named trade policies. A changed negotiator cannot be represented faithfully. On such a pass, expect `needs_serving_changes=true`, `checkpoint=null` and no `best.pt`. Keep the frozen JSON and exact source checkpoint together. Only an encodable planner-only pass can emit a run-local `best.pt`. For a future serving release:

- Preserve the 36 tensors. Set `search.joint=true` and populate all five PLAN fields from the decoded parameters, leaving the rest of the champion preset intact.
- Add a versioned trade mode with validated TRADE settings in Torch metadata and the portable manifest. Propagate it through the mode validator, model loaders, neural and portable adapters and coach. Use the tuned negotiator from `v8_policy.py` with the same planner on greedy trades-on calls. Keep unflagged, legacy, trades-off and room filtering behavior intact. Separate the public-view scorer from experimental imports for portable packaging.
- Recheck direct, server and portable action parity and latency before changing release order. This task leaves every serving file unchanged.

## Laptop verification

Run from the repository root in PowerShell with the release checkpoint above. Probe and benchmark commands regenerate local measurements. The smoke command reuses completed work. The full-size pilot used the same first update, six workers, the probe seed plus 1,000 and output under `runs/v8-probe/pilot/`.

~~~powershell
.venv\Scripts\python.exe -u -m catan.rl.v8_probe
.venv\Scripts\python.exe -u -m catan.rl.v8_play
.venv\Scripts\python.exe -u -m catan.rl.v8_spsa
.venv\Scripts\python.exe -u -m catan.rl.v8_smoke
$env:TEMP = (New-Item -ItemType Directory -Force runs/v8-tests).FullName
$env:TMP = $env:TEMP
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
~~~

The diagnostic JSON files are in `runs/v8-probe/`. The two-worker smoke run in `runs/v8-smoke/` interrupted immediately after the first atomic progress commit, before CSV repair. Its restart and the uninterrupted `runs/v8-smoke-control/` each recorded 7/12 then 5/12 plus wins, one anchor, two distinct screens, all three final fields and two timing games. All normalized summaries, recorded board winners, parameter histories and frozen settings matched exactly, excluding measured seconds and p95 values. Selection SHA-256 was `96e7ee518a8181b67b45bef1780373231eb764b39a8788f533a92f12a5b499da`. Smoke cannot pass. Neither run produced a checkpoint.

The eight v8 tests also cover the update, clipping and averaging, wall budget, rotations, seed separation, gate boundaries, hidden card swaps and RNG changes, corrupted freezes, interrupted confirmation, restored CSV and summary, and the checkpoint format limitation. The full suite passed with **404 passed, one skipped** and one Starlette TestClient deprecation warning in 361.87 s. The process used the local temp directory above, single-thread BLAS and disabled bytecode writes. No pytest options were injected.

No production games ran. Actual 28-worker throughput and timing, the 20-hour trajectory, physical reboot recovery, strength against either field, and serving a tuned negotiator remain unverified.
