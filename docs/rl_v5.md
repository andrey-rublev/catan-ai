# RL v5

The four-seat policy starts with v3a-plus weights and v3a-search2's forecast planner. It keeps the original 1,684 inputs and 330 policy rows intact. Another 55 public inputs describe trading availability, offers remaining, both pending bundles, accepters, and the last exchange including its turn and participants. Confirmations and player features use clockwise seats relative to the actor. The 418 outputs include the permanently masked ID 330.

Search handles ordinary play. When it would pass, the network scores offers against passing. It also scores every non-forced response and partner choice. Public priors favor immediate builds and heuristic replies. Repeated offers and requests exceeding the aggregate supply outside the acting hand are filtered. As in rooms, bots wait three rounds to propose.

One rotating learner samples negotiations per game. PPO uses the final win as the return and updates only the new input columns and policy rows. The learner and Adam state continue across rejected generations. Each rival seat draws independently from the current champion, up to eight earlier champions (initially v3a-plus), or a uniform draw from the five bot styles. `--mix` supplies those three probabilities in order.

## Windows PC launch

Use the existing CUDA-enabled repo venv. Both `checkpoints\v3a-plus\best.pt` and `checkpoints\v3a-search2\best.pt` must be on the PC. These local files are gitignored. The following PowerShell block starts the run and installs a per-user Startup launcher so it resumes at the next sign-in after a reboot. It leaves the launcher idle once the summary exists.

```powershell
Set-Location "$HOME\Downloads\GitHub\catan-ai"
$launcher = Join-Path ([Environment]::GetFolderPath('Startup')) 'catan-ai-v5a.cmd'
@'
@echo off
cd /d "%USERPROFILE%\Downloads\GitHub\catan-ai" || exit /b 1
if exist runs\v5a\summary.json exit /b 0
if not exist runs\v5a mkdir runs\v5a
.venv\Scripts\python.exe -u -m catan.rl.v5 --run v5a --device cuda --workers 28 --hours 20 --games 1120 --gate-games 2400 --style-games 400 --mix 0.4 0.2 0.4 >> runs\v5a\train.log 2>&1
'@ | Set-Content -LiteralPath $launcher -Encoding Ascii
& $launcher
```

Use the same command after a manual interruption. Run only one instance. Follow `runs\v5a\train.log` from a second terminal. Remove the Startup entry after completion with `Remove-Item -LiteralPath $launcher` in the launching shell.

The runner checks the config and both source hashes on resume. It reuses each atomically saved candidate and completed match. An interrupted stage restarts. The 20-hour target counts completed work, excludes downtime and reserves time for final confirmation using recent generation durations. The PC and automatic sign-in restart have not been tested here.

## Gate and serving

Each board uses all four seat rotations with trades on. Only a two-sided 95% Wilson lower bound **above 25%** against three current champions promotes a model. Draws count as non-wins. The styles row samples three distinct styles per board and is diagnostic. Rotations on one board can correlate. Repeated gates also increase the risk of a chance promotion.

`runs\v5a\progress.json` tracks completed generations. At the end, the last promoted model must clear a fresh gate against v3a-search2. `runs\v5a\summary.json` records both fields, promotions, confirmation and the selected relative checkpoint path, or null. Training never publishes a server default. For explicit room selection, copy a candidate to `checkpoints\v5a\candidate.pt` and select it in a four-seat trade room. Keep the filename `candidate.pt` so the server's newest-`best.pt` scan still selects Hard. The room adapter and `catan.rl.serving.load_bot` both read v5 and legacy checkpoints.

## Laptop smoke test

```powershell
.venv\Scripts\python.exe -u -m catan.rl.v5 --run v5-smoke --device cpu --workers 4 --generations 2 --games 8 --gate-games 8 --style-games 8 --epochs 2 --batch 64
.venv\Scripts\python.exe -m pytest -q
```

The two generations took 31.62 seconds of measured work. Counts cover sampled learner decisions. Both gates used the actual Hard checkpoint.

| Generation | Decisions | Offers | Accepts | Declines | Confirms | Wins vs Hard | 95% lower bound | Wins vs styles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 359 | 139 | 19 | 80 | 14 | 4/8 | 21.52% | 6/8 |
| 2 | 346 | 112 | 29 | 70 | 10 | 2/8 | 7.15% | 3/8 |

Neither candidate passed. These tiny matches exercise the pipeline and do not establish a strength gain. The full CUDA run remains pending.
