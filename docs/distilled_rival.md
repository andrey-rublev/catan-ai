# Distilled rival setup forecasts

**Keep v3a-combined.** The frozen blend won 599 of 2,400 games against
three champions. Its nominal two-sided 95% Wilson interval was 23.27%
to 26.73%. The lower bound had to exceed 25%, requiring 642 wins.
Both new modes remain opt-in. No checkpoint was installed.

## Fresh confirmation

The [audit](distilled_rival.json) used boards 9,300,000,000 through
9,300,000,599, rotating the candidate through all four seats in each
field. Six CPU workers ran with one thread each. Player trades were off
and draws counted as non-wins. The two fields used the same seeds.
Neither field had any draws.

| Gate | Observed | Required | Decision |
| --- | ---: | ---: | --- |
| Three champions, 95% Wilson lower bound | 23.27% (599/2,400, 24.96% wins) | >25% | Failed |
| Three heuristics, win rate | 51.00% (1,224/2,400) | ≥46% | Passed |
| Serving p95 | 36.85 ms | <50 ms | Passed |
| First settlement p95 | 392.98 ms | <600 ms | Passed |

After the league workers exited, a single pinned CPU timed 1,042
non-forced `NeuralBot.act` calls over 20 games against heuristics from
9,300,002,400. Mean latency was 17.24 ms and maximum latency was
394.53 ms. Loading and transport were excluded. First-pick p95 uses
only the 20 first settlements, five in each seat. On the reused screen
positions, the blend's 357 ms first-pick p95 was closer to the previous
294 ms champion measurement than to Task 28's 1,099 ms. Timings come
from separate runs and the first-pick sample is small.

| Seat | First picks changed | Baseline wins | Blend wins | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 160 | 157 | 160 | 28 | 25 |
| 1 | 183 | 138 | 138 | 30 | 30 |
| 2 | 133 | 141 | 137 | 23 | 27 |
| 3 | 0 | 164 | 164 | 0 | 0 |
| Total | 476 | 600 | 599 | 81 | 82 |

The baseline is the same board played by four champions. Of 1,800 eligible
first picks, 476 changed and 353 of those changed the winner. The net
effect was one fewer win. Task 28 gained 37 on different boards, so this
comparison does not isolate the effect of replacing its rival model or
its return planner. Rotations correlate. The blend won zero rotations
on 76 boards, one on 452, two on 69 and three on three.

## Policy and agreement

[Task 31](../tasks/31_distilled_rival.md) tests a cheaper version of
[Task 28](rival_opening.md). Set `balanced_opening` on the v3a-combined
preset to `"distilled_blend"` or `"distilled_full"`. Only first settlements
in seats 0 through 2 can change. No new option is required by an existing
checkpoint. The v6 teacher does not implement these experimental modes.

Take the original forecast's three highest scores. For each finalist,
simulate rival settlements until our return using a small regression for
each half of setup. Every simulated actor sees its own public view.
Use the normal road choices and the draft planner for our return. Replay
that prefix at both tables and keep the original draft and heuristic
rivals for any remaining picks. Score the same 24 paths per finalist,
including the original 0.008 draft weight. Full replacement ranks by
the revised scores. The blend averages the original and revised scores.

The [fit](distilled_rival_fit.json) used all eight settlements on each of
640 four-champion boards from 8,930,000,000. Each label is the champion's
forecast score relative to the mean of the ten shortlisted sites. Use
the same seven draft leaders and three production additions in training
and inference. Fit by least squares with a ridge penalty of 64 on
standardized, within-choice differences. The 61 coefficients are in
`catan/rl/distilled_weights.py`. Inference reuses the champion's network
prior and draft scores, then adds production, resource coverage, port and
pair features. It requires no recursive forecast or extra model file.

The held-out 120 boards from 8,931,000,000 include all four seats. A hit
means the champion's actual pick appears in the indicated ranks.

| Pick | Draft top 1 | Distilled top 1 | Draft top 3 | Distilled top 3 |
| --- | ---: | ---: | ---: | ---: |
| First | 162/480 | 182/480 | 318/480 | 338/480 |
| Return | 331/480 | 364/480 | 436/480 | 466/480 |
| Both | 51.35% | 56.88% | 78.54% | 83.75% |

## Predicted return sites

The [replay](distilled_rival_replay.json) starts from actual champion
first picks on 40 boards from 8,922,000,000. Both tables use draft for
our return. Only the intervening rivals differ. Each seat has 40 cases.

| Seat | Draft legal | Distilled legal | Draft exact | Distilled exact |
| --- | ---: | ---: | ---: | ---: |
| 0 | 15 | 21 | 8 | 15 |
| 1 | 24 | 25 | 17 | 13 |
| 2 | 24 | 34 | 16 | 16 |
| Total | 63 | 80 | 41 | 44 |

Distillation recovered a legal site in 26 cases and lost one in nine.
On board 8,922,000,007 seat 0 chose action 99. Draft expected 95,
which was unavailable. The distilled table predicted the actual 113.
On 8,922,000,004 seat 2 opened at 122 and returned at 102 as draft
predicted. The distilled prediction of 94 was unavailable. These are
engine actions. Agreement alone cannot establish playing strength.

## Screen

Six single-thread CPU workers ran four seat rotations on each of 80
reused boards from 8,921,000,000. A pinned worker timed 20 games against
heuristics from 8,921,000,320 after league workers exited.

| Variant | Wins / 320 | Overall p95 | First pick p95 |
| --- | ---: | ---: | ---: |
| Distilled blend | 81 | 33.22 ms | 357.27 ms |
| Distilled full | 76 | 33.19 ms | 381.44 ms |
| Blend with rollout_12 and samples=2 | 70 | 51.63 ms | 377.84 ms |

The [frozen screen](distilled_rival_frozen.json) selected the blend.
Full replacement changed 95 first picks and lost four wins on balance.
The blend changed 58 and gained one. The rollout combination exceeded
the serving limit. It changes both the rollout policy and the sampling
budget, so its result cannot isolate either effect.

For the two opening policies the runner shares the all-champion trajectory
and forks an engine clone with the same RNG state whenever a candidate
picks differently. After that pick all seats use champion search. The
rollout combination uses Task 25's general rotation runner, which checks
for disagreement throughout the game. Independent games reproduced all
12 winners on screen board 8,921,000,002.

## Next experiment

Try predicting Task 28's **score correction for each finalist** directly.
The distilled rivals left 17 more returns legal in replay but reproduced
only three more actual picks. A single wrong rival pick can change the
rest of the draft. On separate training boards, record the difference
between Task 28's revised and original finalist values. Fit a small
regression using the original two tables' scores, their return sites and
the disagreement between them. Check held-out agreement with Task 28's
changed first picks and time the result before another independent gate.

## Reproduction

Use the CPU venv with the RL and test extras and a readable
`checkpoints/v3a-combined/best.pt`. Use unused output directories.
The first command regenerates coefficients into its output directory.
The remaining commands use the checked-in coefficients. Replaying
these known seeds cannot provide another independent gate.

~~~powershell
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
.venv\Scripts\python.exe -u -m catan.rl.distilled_fit --output runs/distilled-refit
.venv\Scripts\python.exe -u -m catan.rl.distilled_replay --output runs/distilled-replay-repeat
.venv\Scripts\python.exe -u -m catan.rl.distilled_audit screen --output runs/distilled-repeat
.venv\Scripts\python.exe -u -m catan.rl.distilled_audit confirm --output runs/distilled-repeat
.venv\Scripts\python.exe -m pytest -q tests/distilled_rival tests/next30 tests/rl_v6 tests/portable_app
~~~

The original confirmation added `--publish` in `runs/distilled-9300000000`.
The script checks the frozen selection, source and coefficient digests
and all four gates before creating a new `checkpoints/v3a-distilled/`.
It refuses an existing destination and checks settings and tensors on
reload before exposing `best.pt`.

The full suite passed with 331 tests and one skip, including the v6 and
portable checks. The earlier run had one transient failure in the coach
archive test. The saved replay validated, and the test passed in isolation
and on the full rerun without server changes. On Windows the runs used
a fresh temporary directory and disabled the shared pytest cache.

~~~powershell
$env:PYTEST_ADDOPTS = "--basetemp=runs/distilled-tests-$([guid]::NewGuid().ToString()) -p no:cacheprovider"
.venv\Scripts\python.exe -m pytest -q
~~~
