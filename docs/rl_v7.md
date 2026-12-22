# RL v7 continuous expert iteration

**Go for the controlled PC experiment.** The offline candidate won **610/2,400 (25.42%, nominal Wilson 95% interval 23.72-27.20%)** against three v3a-combined seats. The result is consistent with parity and a modest loss or gain. The PC run will test whether fresh, more stable search targets and continuous updates help. Keep the original champion installed.

The experiment starts at the original v3a-combined. Gen 91 is an unconfirmed teacher in the laptop data only. Generations 92-129 of the supplied PC history averaged 595.74 wins per 2,400 against the incumbent, 123.74 s of play, 7.01 s of learning and 345.62 s of head-to-head evaluation. The policy had learned a substantial amount about **imitating search**. The match history gives little evidence that its search had become stronger.

## Generation 130 audit

All 140 shards (1,120 games) are excluded from every new fit. Gen 130 itself had already trained on these games in v6a. Its row is descriptive and optimistically biased. Gen 91 generated the games and targets. This is also an on-policy advantage for gen 91. No rows were split across generations.

Each entry is masked cross-entropy in nats / top-1 agreement in percent on searched decisions. The target entropy H is the minimum possible CE for matching the stored distribution. Setup includes roads. Main groups all remaining phases including discards and free roads.

| Phase | N | H | v3a-combined | Gen 91 | Gen 130 (in sample) |
|---|---:|---:|---:|---:|---:|
| All | 85,067 | .361 | 4.621 / 53.55 | .701 / 81.19 | .669 / 83.14 |
| Setup | 17,920 | .807 | 7.178 / 47.93 | 1.254 / 64.44 | 1.228 / 66.15 |
| Robber | 26,883 | 0 | 5.443 / 38.95 | .516 / 79.34 | .462 / 81.62 |
| Main | 40,264 | .403 | 2.935 / 65.79 | .578 / 89.89 | .558 / 91.71 |

Win labels cover all 205,414 non-forced decisions, including raw ones. The actor won 28.73% of these rows. Winners can make more decisions. ECE weights the absolute predicted versus observed frequency gap in ten equal-width probability bins by bin count. The JSON includes counts, predictions and frequencies per bin.

| Network | Win MSE | Mean prediction | ECE | Observed when predicting 80-90% |
|---|---:|---:|---:|---:|
| v3a-combined | .15179 | 29.45% | 1.62 pp | 90.67% |
| Gen 91 | .15153 | 28.08% | 1.61 pp | 90.08% |
| Gen 130 | .14987 | 29.06% | .87 pp | 87.81% |

The gain in win MSE from the base to gen 91 is small. Gen 91 still has .340 nats above the policy floor. Much of its remaining disagreement is in setup and robber decisions, where serving uses explicit planners.

### Matched CPU sweep

Each run starts from the base weights via v6 warm expansion, with Adam, batch 1,024, constant LR, terminal value labels and the v6 margin loss. Each pass uses every seventh shard from 128 and 129 (320 games, 58,402 decisions, 23,970 searched). Post-pass train metrics use every fourth fit shard and validation uses every tenth shard from 130 (112 games, 8,651 searched). Same subsets and shuffle seeds throughout. These fixed subsamples keep the four-thread sweep to about eight minutes wall time. The validation set informs hyperparameters and cannot establish strength.

| Net | LR | Pass | Train CE | Val CE | Val top-1 % | Train MSE | Val MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512x4 | 3e-5 | 1 | 3.179 | 3.365 | 56.21 | .17350 | .15954 |
| | | 3 | 1.679 | 1.845 | 57.62 | .17826 | .16915 |
| | | 6 | 1.222 | 1.412 | 60.12 | .17056 | .16608 |
| 512x4 | 1e-4 | 1 | 1.654 | 1.785 | 57.55 | .18427 | .17481 |
| | | 3 | 1.057 | 1.273 | 62.14 | .16872 | .16643 |
| | | 6 | .859 | 1.180 | 64.47 | .15972 | .16217 |
| 512x4 | 3e-4 | 1 | 1.143 | 1.306 | 60.19 | .17176 | .16816 |
| | | 3 | .792 | 1.143 | 65.30 | .15426 | .16052 |
| | | 6 | .602 | 1.185 | 66.57 | .12979 | .16414 |
| 768x6 | 3e-5 | 1 | 2.734 | 2.893 | 56.84 | .16722 | .15560 |
| | | 3 | 1.220 | 1.324 | 59.77 | .16990 | .16546 |
| | | 6 | 1.075 | 1.193 | 63.47 | .16790 | .16370 |
| 768x6 | 1e-4 | 1 | 1.288 | 1.386 | 58.51 | .17194 | .16513 |
| | | 3 | 1.018 | 1.173 | 63.96 | .16443 | .16091 |
| | | 6 | .850 | 1.133 | 66.04 | .15490 | .15916 |
| 768x6 | 3e-4 | 1 | 1.092 | 1.212 | 62.13 | .16800 | .16356 |
| | | 3 | .797 | 1.130 | 65.90 | .14866 | .16121 |
| | | 6 | .554 | 1.289 | 67.15 | .08745 | .19167 |

**Use 512x4, peak 1e-4, six expected exposures.** The low LR leaves the short fit undertrained. At 3e-4 both networks start memorizing this limited data by pass six, even as top-1 rises. At 1e-4 the wider net improves validation CE by .046 and MSE by .003 at pass six but takes about twice as long per pass and would increase CPU inference cost. There is no clear hard capacity ceiling here. The sweep cannot prove that the long v6 run needed more optimization alone. Prioritize broader fresh targets and preserve the current serving architecture.

## Search budget

Six full games starting at 690,000,000,000 followed the serving trajectory. At every non-forced root, compare seeds 7301 and 8934171 with the same public position. Each multiplier scales both adaptive samples and complete 12-path balanced opening schedules. Timings are single-worker CPU milliseconds per call averaged over both seeds with two concurrent workers, including target construction. TV is mean total variation distance between policies. All 1,308 serving-scale choices matched the serving bot. All sampled actions were legal.

| Scale | All agreement | TV | All ms | Rollout agreement / ms | Settlement agreement / ms |
|---|---:|---:|---:|---:|---:|
| Serving | 96.18% | .0521 | 24.27 | 819/858 / 16.04 | 37/48 / 370 |
| 2x | 97.63% | .0384 | 43.86 | 837/858 / 25.64 | 38/48 / 733 |
| 4x | 98.62% | .0271 | 84.92 | 847/858 / 45.65 | 41/48 / 1494 |

The 402 remaining decisions agreed at every scale. **Double rollout samples to 10** (5 initial, up to 20 total), but keep one balanced opening schedule. Doubling opening cost bought one extra agreement in a small sample. Doubling rollout cost again saved ten disagreements. Stability measures sampling noise and cannot measure strength. Search all setup and robber decisions plus 60% of other decisions, about 69% overall given the v6 phase mix. The independent sampling stream never draws from the game RNG.

V7 calls v6's scored rollout and opening functions on the acting seat's view. Subtract the winning action's heuristic and policy bonus or weighted draft score to recover its mean rollout win value. Mix 50% of this estimate and 50% terminal win for scored roots. Use terminal labels alone for raw actions, unscored special moves and old shards. The v6a archives store distributions without absolute root values, so the mixing weight is a configurable hypothesis. The auxiliary loss remains 0.1 times MSE of the final VP gap divided by ten. Only searched rows contribute policy loss.

## Continuous learner and recovery

- Adam warms up over 150 steps and cosine decays from 1e-4 to 2e-5 at step 350,000, then stays there. Clip norm at 1. The EMA starts at the source parameters and takes 0.5% of the new parameters after every update. Self-play uses this EMA every generation. The margin head stays outside the serving model.
- Keep a 12-generation replay window. Read every fresh shard once and draw up to five more generations' worth of older shards uniformly without replacement. Each shard sees about six passes over its lifetime at steady state. This limits repeat fitting on small early buffers. Reuse v6 shuffling in groups of eight shards. The steady batch budget is about 1,250 Adam steps per generation at batch 1,024.
- Every eighth generation play 1,200 games against three original champions. Roll back at 270 wins or fewer (two-sided Wilson 95% upper bound below .25). Restore the last non-rejected model, EMA, optimizer, schedule, margin head and replay window, or restart from the original if necessary. Advance the board seeds even after rollback. A check that did not detect drift gives no proof of improvement. Repeated checks can still cause false rollbacks.
- The CSV uses the v6 columns. Champion identifies the teacher generation, skipped rows have blank wins, and accepted means a scheduled check retained a recovery snapshot. Blank preliminary and raw results are intentional. The atomic progress file commits a generation before CSV replacement and pruning. Restart the same command in a single instance. The manifest checks settings and source SHA-256. Partial generations restart on the same seeds. Downtime and discarded partial work are excluded.
- Keep only the current and up to three retained snapshots plus live and rollback replay. Even 25 generations at 30 MB each and five 43 MB model pairs plus selected weights are about 1 GB. The supplied archives were about 20 MB per generation. This estimate is for the launcher below.
- Training, periodic checks, screening and confirmation start at 700, 720, 740 and 760 billion respectively. Each generation, match or field advances within its own range by one million board seeds. Validate the spans and complete rotations before starting. The smoke mode adds 100 billion. All evaluation uses original serving settings and one candidate seat per game, rotated through all seats on each board.
- Screen the latest three distinct generations from the retained snapshots and current EMA on 800 games each, on disjoint blocks. Freeze the most wins (latest generation breaks ties) and its SHA-256 in progress before confirmation. Confirm once on 4,800 games vs three originals and 2,400 vs three heuristics. A completed field is reused on resume. An interrupted field restarts on its same boards. Pass requires at least 1,259 champion wins (lower Wilson bound strictly above .25) and 1,104 heuristic wins (rate at least .46). Intervals are nominal since rotations may correlate.
- The run directory holds selected.pt and, only on success, best.pt. Both are serving-only. The summary records both fields, both bounds, seeds, games, wins and the overall passed flag under confirmation. No automatic installation. Smoke mode cannot pass.

## PC budget and launch

The v6a measurements above anchor the projection for 28 workers. Using the measured costs for eight settlement choices and about 143 sampled-or-skipped rollout opportunities per game, play cost scales roughly as (8 x 370 + .6 x 143 x 25.64) / (8 x 370 + .25 x 143 x 16.04) = 1.46. Allow 170-210 seconds for 1,120 games and 15-25 seconds for CUDA learning including replay and EMA. A 1,200-game check takes about 173 seconds at the v6 rate, or 21.6 seconds per generation amortized. Reserve about 1,380 seconds for all final games at champion speed. Expect roughly 275-340 generations in 20 hours, 10-13% of time in matches, and about 17k-21k updates/hour versus 4.4k in v6a. The runner reserves recent maximum training/play cost and projected remaining checks, screens and confirmations. Actual elapsed time can vary.

Exact contents of `runs\run-v7a.cmd` on the Windows RTX 3060 PC, assuming the CUDA venv and `checkpoints\v3a-combined\best.pt` are already present. The launcher is documented only.

~~~bat
@echo off
cd /d "%USERPROFILE%\Downloads\GitHub\catan-ai" || exit /b 1
if exist runs\v7a\summary.json exit /b 0
if not exist runs\v7a mkdir runs\v7a
.venv\Scripts\python.exe -u -m catan.rl.v7 --run v7a --device cuda --workers 28 --hours 20 --games 1120 --width 512 --blocks 4 --fraction 0.6 --scale 2 --openings 1 --root-weight 0.5 --replay 12 --passes 6 --batch 1024 --lr 0.0001 --decay-steps 350000 --ema 0.995 --interval 8 --gate-games 1200 --screen-games 800 >> runs\v7a\train.log 2>&1
exit /b %errorlevel%
~~~

## Laptop verification

From the repo root in PowerShell, use clean output directories for a new experiment. The sanity and smoke commands reuse completed work.

~~~powershell
.venv\Scripts\python.exe -u -m catan.rl.v7_diagnosis
.venv\Scripts\python.exe -u -m catan.rl.v7_play
.venv\Scripts\python.exe -u -m catan.rl.v7_smoke
.venv\Scripts\python.exe -u -m catan.rl.v7_sanity
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
~~~

See `runs/v7-diagnosis/audit.json` and `stability.json` for the tables and calibration bins. The two-worker CPU smoke test interrupted after the first atomic progress write before CSV repair. After restart, generation 2 used generation 1's EMA and both generations' shards. The resumed model, raw learner, margin, Adam state and step count matched the separate uninterrupted control exactly. Generation 1 collected 501 decisions in 6.83 s and generation 2 collected 453 in 9.03 s (60.2 decisions/s combined). 653/954 decisions had search targets and 411 had scored values. A transient Windows replace failure during selection led to bounded retries for CSV and JSON writes. The saved screen was reused on restart. These four-game matches test recovery only.

The suite passed with 377 passed, one skipped and one FastAPI deprecation warning. Windows denied access to the shared pytest temp root. I set the shell's TMP and TEMP to the absolute path of `runs/v7-tests` for the test command above. No pytest configuration or additional pytest options were used.

### Offline sanity check

One fit used every shard from 128 and 129 for six passes, 2,240 games and 411,704 unique rows. With four CPU threads, 2,515 updates took 331 s (7.6 steps/s, about 7,460 row exposures/s), overlapping some other checks. It used the v7 defaults, including warm-up, decay, EMA and margin. The legacy shards have no root values, so this fit uses terminal labels throughout. It cannot test the stronger teacher, mixed labels or continuous feedback.

On the complete 130 holdout, its EMA reached .893 CE, 74.26% top-1, .15386 MSE, 28.81% mean win prediction and .49 percentage points ECE. Better calibration than the original came with slightly worse win MSE. Policy agreement alone is a poor selection criterion.

The frozen candidate played three v3a-combined opponents with the original serving preset in every seat. The ten blocks in `runs/v7-sanity/sanity.json` cover all four rotations of each board from 9,700,000,000 through 9,700,000,599, with no interim selection.

The 240-game blocks yielded 55, 77, 61, 67, 63, 60, 55, 55, 60 and 57 wins, with zero draws. Six workers took 2,407.09 s for 2,400 games (0.997 games/s). The checkpoint digest, serving preset, disjoint seed blocks, summed wins and Wilson bounds were checked after completion. The offline candidate stays under `runs/v7-sanity`.

The CUDA run, physical reboot, long-run disk usage, real drift recovery, full production screens and untouched confirmation remain unverified. The PC run was not started. No checkpoint was installed.
