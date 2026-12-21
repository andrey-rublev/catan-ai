# RL v6 expert iteration

The installed starting champion is `v3a-search2` with a 512-wide, four-block residual network and forecast opening search. The experiment uses its 330-action game without player trades, matching the Hard search audits. There is no change to serving or installed checkpoints.

## Training and promotion

- All four seats use the current champion. Every non-forced setup and robber decision uses search. `--fraction .25` samples other non-forced decisions independently of the engine RNG. Remaining decisions use masked greedy network inference. A forced move just advances the engine.
- `--search champion` reads the checkpoint preset. Alternatives are `forecast`, `draft` and `tree` for self-play only. The gate and saved models always use the starting champion's serving configuration.
- The serving rollout and forecast APIs return only an action. `v6_search.py` mirrors their root scoring with the shared public determinization, draft, advancement and leaf evaluator. It plays the same argmax and converts shortlist scores to a softmax at temperature 0.045. Single choices including robber, road placement during setup, discards and immediate wins have one-hot targets. Tree search supplies its own distribution. Adaptive search uses the initial scores if one move wins outright and the final scores of the surviving moves otherwise. On two real checkpoint games from seed 612000000000, all 484 non-forced choices matched serving. Recheck parity if the planners change.
- Compressed shards store clockwise public observations in float16, packed legal masks, float32 relative policy targets, a search flag and both terminal labels. Raw decisions retain the chosen action as a one-hot. Only searched examples contribute to cross-entropy. Every example contributes win MSE (draws count as zero) and 0.1 times MSE for (own final VP minus highest opposing final VP) / 10. The auxiliary linear head reads the normalized trunk and stays outside the serving state dict.
- `--replay 3` keeps three generations including the current one. Training shuffles shards and decisions in groups of eight shards to bound memory. The learner and Adam continue across rejections. Only promotions change the teacher and gate opponent.
- Optional `--width 768 --blocks 6` expands the learner. Widening appends mean channels and rescales residuals to preserve variance, compensates the affine LayerNorm gains and starts new outgoing connections at zero. Added blocks initially return zero residuals. The original logits and win probability are preserved to floating-point precision. On 12 opening observations, widening the champion to 768 with six blocks changed unmasked logits by at most 0.000039 and values by less than 0.0000004.
- Each gate uses fresh boards against three incumbents with all four seat rotations. A two-sided Wilson 95% lower bound above 25% promotes the candidate (642/2,400 wins required). A separate 400-game diagnostic draws three different styles per board. The JSON rows include the mixed result and breakdown by rival style. Rotations can correlate and repeated testing can give chance promotions. Confirm any winner on fresh boards before installation.

## Laptop measurements

Single CPU worker, one BLAS thread, identical 12 starting seeds per mode. Timings include game play and construction of training arrays, excluding model loading and disk writes. Different policies lead to different game lengths.

| Mode | Decisions | Searched | Seconds | Decisions/s |
| --- | ---: | ---: | ---: | ---: |
| Raw everywhere | 2,425 | 0 | 1.85 | 1,308 |
| 25% plus setup and robber | 2,493 | 1,010 | 27.42 | 90.9 |
| Full search | 2,524 | 2,524 | 50.76 | 49.7 |

Reproduce in PowerShell from the repo root with the CPU venv.

~~~powershell
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
.venv\Scripts\python.exe -m catan.rl.v6_play --games 12
.venv\Scripts\python.exe -u -m catan.rl.v6 --run v6-smoke --device cpu --workers 4 --generations 2 --games 8 --gate-games 8 --style-games 8 --batch 128
.venv\Scripts\python.exe -m pytest -q
~~~

The smoke run in `runs/v6-smoke/` took 47.21 seconds of measured work. Neither gate passed. These short matches check the pipeline and cannot establish strength.

| Generation | New decisions | Searched | Replay rows | Policy CE | Gate | Styles | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,710 | 689 | 1,710 | 3.412 | 3/8 | 4/8 | 25.04 |
| 2 | 1,512 | 626 | 3,222 | 3.361 | 1/8 | 8/8 | 22.17 |

All 276 repo tests passed, including 10 v6 cases. Windows denied access to the shared pytest directories, so the run used a fresh `--basetemp` under the smoke directory and disabled pytest caching through `PYTEST_ADDOPTS`. Replaying the first shard of each generation reproduced all arrays for 868 decisions. Both candidate checkpoints loaded through the room adapter.

## Windows PC launch

Start with **2,240 self-play games per generation**. The four-worker smoke measured 13.14 s for 16 self-play games, 22.74 s for 16 gate games and 6.33 s for 16 style games. Scaling these wall times by 4/28 gives about 263 s for self-play, 487 s for 2,400 gate games and 23 s for 400 style games. Allowing 30–90 s for replay, CUDA updates and overhead gives **13.4–14.4 minutes** per generation, about 83–89 generations in 20 h. This assumes similar effective per-worker speeds. The short smoke includes worker startup and scheduling delays. Actual PC speed, disk throughput and CUDA time are unmeasured.

If the [combined search experiment](combined_search.md) is installed before launch, use **1,120 self-play games** with `v3a-combined`. I tested the frozen adaptive preset with the same weights on the first six benchmark seeds. Raw, mixed and full rates were 1,126, 38.8 and 32.9 decisions/s respectively. All 336 choices on the two parity boards matched serving. At 4.76 s per mixed game, 6.45 s per full game and an estimated 1.61 s per styles game (one search seat), 28 workers would need about 766 s plus overhead. The estimate assumes linear scaling from one worker.

Use the existing CUDA venv and copy the installed champion's gitignored `best.pt` and `best.json` to the same checkpoint directory on the PC. Run this PowerShell block once on the PC. It selects the combined preset only when the next20 report and a passing installation are present, writes the chosen settings into the launcher and starts a single foreground process.

~~~powershell
Set-Location "$HOME\Downloads\GitHub\catan-ai"
New-Item -ItemType Directory -Force -Path runs | Out-Null
$champion = 'v3a-search2'
$games = 2240
if ((Test-Path docs\next20.md) -and (Test-Path checkpoints\v3a-combined\best.json) -and
    (Get-Content checkpoints\v3a-combined\best.json -Raw | ConvertFrom-Json).passed) {
    $champion = 'v3a-combined'
    $games = 1120
}
if (-not (Test-Path "checkpoints\$champion\best.pt")) { throw "Missing $champion checkpoint" }
@"
@echo off
cd /d "%USERPROFILE%\Downloads\GitHub\catan-ai" || exit /b 1
if exist runs\v6a\summary.json exit /b 0
if not exist runs\v6a mkdir runs\v6a
.venv\Scripts\python.exe -u -m catan.rl.v6 --run v6a --champion $champion --search champion --device cuda --workers 28 --hours 20 --games $games --gate-games 2400 --style-games 400 --fraction 0.25 --temperature 0.045 --replay 3 --epochs 1 --batch 1024 --lr 0.00003 >> runs\v6a\train.log 2>&1
exit /b %errorlevel%
"@ | Set-Content -LiteralPath runs\run-v6a.cmd -Encoding Ascii
& .\runs\run-v6a.cmd
~~~

After a reboot, rerun `& .\runs\run-v6a.cmd` from the repo root. Use one instance. The settings and source digest must match. Atomic `progress.json` commits a completed generation and repairs `generations.csv` on restart. The CSV leaves `pre_wins` and `raw_rate` empty because v6 runs every full gate without a preliminary or raw match. Elapsed seconds are cumulative. An interrupted generation restarts with the same seeds. Downtime and interrupted work are excluded from the budget. The runner reserves the longest of the last three generation times before starting another.

At completion `runs\v6a\summary.json` records all rows and promotions. The last promotion yields a serving-only `runs\v6a\best.pt`. With no promotions the checkpoint is null. No model is published automatically. The CUDA run, physical reboot and independent strength confirmation remain untested.
