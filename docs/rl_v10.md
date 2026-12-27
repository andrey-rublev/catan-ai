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

## A champion with turn plans (`v7a-turns`)

The planned v10a run tunes `v7a-turns`. Added on 2026-12-24, before its first game:

- **`plan_lead` is tuned**: how far a whole turn must lead before it replaces the usual choice. Released .01, step .005, limits 0 to .02.
  It was chosen from an evaluator, never from games.
- **`prior` is not tuned.** Lower values make the search try more moves, and v7a-turns has 1.9 ms to spare on the laptop (48.1 of 50 ms). v8a had
  pushed `prior` to the bottom of its range, and with turn plans those settings took 55.9 ms and failed.

One step either side of the champion, on 204 decisions in self-play from seed 2,210,000,000,000. "Work" is rollouts per decision, which other
programs on the computer cannot disturb. The sample is small: one decision is 0.5%.

| Setting | Changed decisions, down / up | Mean work, down / up | p95 work, down / up (champion 87) |
|---|---:|---:|---:|
| `prior` | 1.5% / 0.5% | x1.05 / x0.99 | 101 / 87 |
| `plan_lead` | 2.0% / 1.0% | x1.02 / x0.96 | 87 / 87 |
| `plan_errors` (left out) | 0.5% / 0.0% | x1.00 / x1.00 | 87 / 87 |
| all of v8a's settings | 5.4% | x1.03 | 101 |

**A pass on the PC is not enough to install.** The PC's cores are faster than the laptop's, so its 50 ms limit is easier. Time `best.pt` on one
pinned laptop core first. Both p95 values must be below 50 ms there too.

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

## Result of v10b (2026-12-27)

Twenty hours on the PC with v11a-both as the champion: 467 generations. The selected settings won 1,160 of 4,800 = 24.17%
against three v11a-both (95% interval 22.98% to 25.40%); a pass needed 1,259. **Missed**, so nothing was written or installed.
