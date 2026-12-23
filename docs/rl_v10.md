# v10 champion settings

Save this as `runs\run-v10a.cmd` on the PC. Launch it after v9a exits. Repeat it to resume.

```bat
@echo off
cd /d "%~dp0.."
if not exist runs\v10a mkdir runs\v10a
.venv\Scripts\python.exe -u -m catan.rl.v10 --run v10a --champion checkpoints\v7a-trader\best.pt fced05d89fad4fc2b9dc09f720d78c9c475239ca86ca20e55da7acb0938b0081 --hours 20 --workers 28 >> runs\v10a\train.log 2>&1
exit /b %errorlevel%
```

For another champion change the path and SHA-256 together and replace every `v10a` with a fresh run name.
Use `<release>\best.pt` because the parent directory supplies the champion label.
Keep the checkpoint and Python sources unchanged during a run. Both hashes bind `v10.json` and `selected.json`.

v10 reuses v8's ten-coordinate SPSA, schedule, drift checks, three finalist choices and recovery journals.
Offsets start at the released selective or tuned values and clip to the serving bounds.
Opponents and the heuristic control use the original portable policy.

| Field | First production seed | First smoke seed | Production boards |
|---|---:|---:|---:|
| Optimization | 2,000,000,000,000 | 2,100,000,000,000 | 84 per iteration |
| Drift | 2,020,000,000,000 | 2,120,000,000,000 | up to 160 per 16 iterations |
| Screens | 2,040,000,000,000 | 2,140,000,000,000 | 300 per distinct finalist |
| Champion | 2,060,000,000,000 | 2,160,000,000,000 | 1,200 |
| Paired heuristics | 2,061,000,000,000 | 2,161,000,000,000 | 600 for both |
| Pinned timing | 2,062,000,000,000 | 2,162,000,000,000 | 20 |

Stride is 1,000,000 per iteration, drift check or screen through 9,999 iterations. Test play uses 2,200,000,000,000.
Confirm once. Require at least 1,259/4,800 against three champions, at most 24 wins behind control
on 2,400 paired heuristic games and both p95 times below 50 ms.
A pass writes only `runs\v10a\best.pt` with tuned settings. Nothing is installed.

## Local verification

Used the launcher arguments with `--smoke --workers 3` and separate temporary run names.
Interrupted after update one, before CSV repair. The resumed and uninterrupted runs matched
on all board journals, parameters, selection and summary excluding measured times.
Both updates scored 4/12, drift 2/4. Two distinct screens scored 0/4 and 1/4.
The second won 1/4 against champions and 2/4 against heuristics versus control's 1/4.
Selection SHA-256 was `65be1971c311f23a5a3ff0887e26897350ff9c7a7019c68a84b129a8221f1853`.
Smoke cannot promote. A synthetic pass loaded in Torch and portable.
The full pytest run passed 337 and skipped 5. Windows denied access to pytest's shared temp folder.
All 115 setup errors passed on a targeted retry with a fresh temp directory.
The PC launcher, production performance and playing strength remain unverified.
