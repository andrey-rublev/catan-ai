# Short wins in simulated turns

**Keep v3a-combined.** The frozen 12-step search cleared the heuristic
threshold. It missed the champion and latency gates. No checkpoint was
installed. The source digest matched before and after evaluation.

## Fresh confirmation

The [audit](rollout_finish.json) covers boards 9,100,000,000 through
9,100,000,599 with four candidate seat rotations per field, six CPU
workers, one thread each, and no player trades. Draws count as non-wins.
There were no draws.

| Three opponents | Wins | Rate | Nominal 95% Wilson interval | Gate |
| --- | ---: | ---: | ---: | --- |
| v3a-combined | 610/2,400 | 25.42% | 23.72%–27.20% | Lower bound must exceed 25%, requiring 642 wins |
| HeuristicBot | 1,221/2,400 | 50.88% | 48.88%–52.87% | Passed the 46% minimum |

The head-to-head evaluator shares identical play across seat rotations.
Both policies are stateless and seed search from the observation. At the
first disagreement, the rotation where the current actor is the candidate
continues on an engine clone with its own copy of the same RNG state.
The other rotations continue together. Eight independently played games
on the first two screen boards reproduced all eight winners. Serving and
v6 search agreed on all 407 non-forced choices checked in one rotation
per board with the 12-step candidate in seat zero.

Rotations can correlate strongly, so the Wilson intervals use the requested
per-game calculation and should be interpreted cautiously. Across the 600
fresh boards, the candidate won zero rotations on seven boards, one on 576
and two on 17. The winning seat stayed the same across all four rotations
on 565 boards.

After the league workers exited, 20 games against heuristics from
9,100,002,400 yielded 936 non-forced `NeuralBot.act` calls on one pinned
logical CPU. The mean was 21.64 ms, **p95 was 111.17 ms** against a strict
50 ms limit, and the maximum was 324.04 ms. Loading and transport are excluded.

## Policy and selection

The [brief](../tasks/25_rollout_finish.md) defines two new opt-in endgame
modes. Use `replace(BASE, endgame="rollout_12")` or `"rollout_36"` with
`BASE` from `catan.rl.rollout_finish`. Both retain root tactics, defense,
balanced openings, adaptive sampling and the champion weights. Existing
settings retain their serialization and use zero extra rollout steps.

Each simulated player, including the root seat on its own continuation,
checks for a win before a non-forced heuristic decision. At seven or more
points including own hidden points, search main, pre-roll and free-road
positions to depth one and then two. Both depths share a cap of 12 or 36
engine steps per decision. Rebuild from that actor's public observation
using an independent RNG. Consider deterministic trades, placements and
card plays. Require an engine win and replan on the next action. Otherwise
use the heuristic on the same view. The cap and move filter can miss wins.

An early replay showed both caps exhausted before finding the two-road win
on board 8,922,000,004. I stopped the preliminary screen before selection,
prioritized two legal edges meeting in a gap and pruned one-road extensions
too short to take the award unless they join existing trails. Both budgets
then found edges 46 and 52 on turn 62. I restarted the screen on the same
reused boards. The fresh boards were reserved for the frozen policy.

| Mode | Wins vs three v3a-combined | Rate | Screen p95 |
| --- | ---: | ---: | ---: |
| rollout_12 | 81/320 | 25.31% | 98.62 ms |
| rollout_36 | 83/320 | 25.94% | 112.25 ms |

Both rows played each seat on boards 8,921,000,000 through 8,921,000,079.
The rule prefers more wins among rows under 50 ms, with ties going to the
smaller cap. Both exceeded 50 ms, so the faster row won. The runner wrote
the [frozen settings](rollout_finish_frozen.json) before confirmation.

## How often did it matter?

I repeated the [Task 21 replay](combined_search.md) on 40 four-player
v3a-search2 games from 8,922,000,000. For each turn, take the first
non-forced main-phase decision with a verified winning line. Play the
rest of that turn on separate clones under each rollout policy.

| Verified line length | Turns | Heuristic wins | 12-step wins |
| --- | ---: | ---: | ---: |
| 1 | 8 | 6 | 8 |
| 2 | 16 | 10 | 16 |
| 3 | 13 | 8 | 9 |
| 4 | 1 | 0 | 0 |

The short search converted every verified one- and two-action win in
this sample. On longer lines, the heuristic can still make a useful
first move and leave a short finish.

In 20 separate games of four v3a-combined players from 8,922,000,000,
I queried the frozen candidate alongside the champion on the same real
decisions and played the champion's move. Of 973,281 non-forced simulated
choices, 45,845 had at least seven own points. The search found 1,904
winning lines and overrode 821 heuristic actions across 127 real decisions.
Only **4 of 3,738** real choices changed. Better conversion in isolation
rarely changed which move scored highest.

## Latency follow-up

After confirmation I retimed the champion and three budgets on the same
20 reused games from 8,921,000,320 using the pinned serving timer. Only
the candidate's `samples` setting varied. The balanced opening uses its
own fixed path count. Differences in play change the number of decisions.

| Planner | Initial to final worlds | Calls | Mean ms | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| v3a-combined | 3 to 10 | 1,041 | 16.07 | 30.52 |
| Frozen, samples 5 | 3 to 10 | 1,045 | 22.37 | 96.87 |
| Samples 3 | 2 to 6 | 1,017 | 16.50 | 50.10 |
| Samples 2 | 1 to 4 | 1,047 | 15.19 | 48.92 |

The lowest budget barely cleared 50 ms on these boards. Its strength
is unmeasured. No follow-up variant entered confirmation.

## Reproduce

Use the repo venv with the RL and test extras, the v3a-combined source
and a new output directory. This reuses the fixed seeds. Timing can vary
and affects selection. Omit publication when replaying the experiment.

~~~powershell
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
.venv\Scripts\python.exe -u -m catan.rl.rollout_finish --workers 6 --output runs/rollout-finish-repeat
.venv\Scripts\python.exe -m pytest -q tests/rollout_finish tests/next24 tests/rl_v6
~~~

The original run used `--output runs/rollout-finish-9100000000-bridges --publish`.
The script recomputes the gate, checks the source digest and requires an
unused checkpoint directory before staging a model. It checks settings
and every tensor on reload before exposing best.pt.

## Next experiment

Test opening forecasts against more realistic return picks. The current
forecast models draft and heuristic rivals. On reused boards, measure how
often these rivals leave a high-value second site that the champion would
take. Try a short list of rival replies scored by the champion's existing
opening policy, reusing replies across identical setup positions. Measure
site changes, strength and opening latency before a fresh gate.
