# Joint tuning of the serving planner

**Keep v3a-combined.** The frozen fast_pair fallback missed promotion by
29 wins. It cleared both latency limits and the heuristic threshold. No
checkpoint was installed.

## Independent confirmation

The [audit](joint_search.json) used board seeds 9,600,000,000 through
9,600,000,599. The candidate played each seat once per board in each
field, with six single-thread CPU workers. No games ended in a draw.
The script reloaded the frozen selection and checked the planner and
source checkpoint hashes before and after the matches.

| Check | Observed | Required | Result |
| --- | --- | --- | --- |
| Three champions | 613/2,400 (25.54%), Wilson lower bound 23.84% | Lower bound >25%, at least 642 wins | Failed |
| Three heuristics | 1,197/2,400 (49.875%) | At least 46% | Passed |
| Serving p95 | 33.33 ms | Below 50 ms | Passed |
| First-pick p95 | 503.90 ms | Below 600 ms | Passed |

The nominal two-sided 95% Wilson interval against champions is 23.84%
to 27.32%. Rotations can correlate. The [board results](joint_search_boards.json)
record seed, all-champion winner, then winners with the candidate in
seats 0 through 3. The winner changed in 698 rotations. The candidate
won zero rotations on 114 boards, one on 370, two on 105 and three on
11. Treating boards as independent and computing the standard error of
the mean paired difference gives a gain of 0.54 percentage points with
an approximate 95% interval from −0.78 to +1.87 points.

| Candidate seat | Baseline wins | Candidate wins | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| 0 | 157 | 167 | 50 | 40 |
| 1 | 143 | 144 | 46 | 45 |
| 2 | 147 | 149 | 49 | 47 |
| 3 | 153 | 153 | 32 | 32 |
| Total | 600 | 613 | 177 | 164 |

After match workers exited, one pinned CPU timed 948 non-forced
`NeuralBot.act` calls over 20 games against heuristics starting at
9,600,002,400. Mean latency was 18.66 ms and maximum 505.93 ms.
The first-pick measurement covers only 20 calls, five per seat.
Loading and transport are excluded.

## What the champion uses

[Task 36](../tasks/36_joint_search.md) fixed the design before implementation.
The checkpoint is v3a-combined. All candidates use its original 330-action
network weights. The experiment uses four players with player trades off.

| Setting | Champion | Screen |
| --- | --- | --- |
| Tree worlds, simulations | 0, 6 dormant | No tree search, exploration constant or wall-clock cutoff |
| Search seed | 7301 + 100 × turn + 4 × setup index + seat | Fixed, mixed with board numbers and resources during setup |
| Policy shortlist | 3 plus the heuristic if missing | 2, 3, 4 |
| Prior temperature | 1 | 0.75 to 1.25 |
| Prior weight | 0.08 × (policy probability + 0.5 for heuristic) | 0.045 to 0.115 |
| Samples | 5, giving 3 initial and 10 final worlds | 3 to 6 in sample, 2 for reduced triple |
| Close score tolerance | 0.045 | 0.025 to 0.065 |
| Rollout horizon | 1 round, 4 turns to own main phase | Fixed |
| Rollout, direct network, VP margin weights | 1, 0, 0 | Fixed. No VP-margin head |
| Opening shortlist | Top 7 draft + 3 production | Fixed |
| Opening simulation | 2 tables, 12 paths per table, through turn 13 + seat | Fixed |
| Draft weight | 0.008 | 0.004 to 0.012 |
| Rival blend | Off | Off or average original and revised scores at setup indices 0 to 2 |
| Finalists, reply sites, reply paths per table | Inactive | 3, 4, 3 in original rival blend or 2, 2, 1 for reduced cost |
| Root finish | From 7 VP, depth 4, 256 steps, immediate fallback from 8 VP | Fixed |
| Defense | 8 visible VP, road threat requires 2 resources | 7, 8, 9 visible VP |
| Same-victim tile redirect | Off | Off or on after tactics |
| Simulated finish | Off | Off or 12 steps at depth 2 from 7 VP |

Each nonterminal rollout leaf contributes the network win estimate, each
terminal leaf a 0 or 1. The first pass uses half the sample setting rounded
up. If multiple moves lie within the tolerance of the best, they get more
worlds up to twice the setting. Dice streams are paired. Temperature applies
to the acting player's masked logits including setup. The small rival model
uses the original temperature and draft weight. Reduced paths use the first
path of the usual schedule and lose its full balance.

Draft, forecast, balanced setup, endgame and adaptive search remain enabled.
Routes, economy and connect remain off. The fixed scoring details are in
[draft.py](../catan/rl/draft.py), [forecast.py](../catan/rl/forecast.py) and
[tree.py](../catan/rl/tree.py). In resource order, production widening uses
(1, 1, 1.1, 1.55, 1.7). The draft pair uses (0.9, 0.9, 1, 1.45, 1.55),
full credit through 5 pips then 0.55, matching port credit 0.8 above 2,
generic port 2.3, starting hand 0.65 and coverage 0.6 capped at 2.
Draft reply tables mix 0.55 and 0.45 with opponent cost 0.65 times the
sum divided by 3. The nested pair estimate uses (0.78, 0.78, 1.05, 1.45,
1.55), surplus 0.45 above 5, starting hand 0.5 and ports 0.65 above 2
or 1.8 generic. Site weights are (1, 1, 0.96, 1.24, 1.22), diversity
0.7, generic port 2.4, coverage 2.2 and specific port 0.45.
Robber strength is visible VP + 0.4 × dev count. Score adjacent levels
by squared strength divided by 25, dice pips and (0.9, 0.9, 1, 1.3, 1.45,
0 for desert), adding 10 + 0.25 × squared victim strength for theft.
Self-blocks score −1000. The optional redirect retains the victim.

## Optimizer trace

The [frozen screen](joint_search_frozen.json) includes every sampled
vector, the first-pick times, cumulative results and both source hashes.
The run used runs/joint-35b. An earlier timing run stopped when PyTorch
rejected a NumPy scalar. Converting the sampled parameters to Python
numbers allowed safe loading. Timing restarted before any league games.

Generate 12 Latin-hypercube rows with NumPy seed 35, taking stratum
midpoints and rounding continuous values to six decimal places. Independently
permute the columns for shortlist, samples, prior, temperature, close gap,
draft weight, defense, tile and rival. Use the reduced reply budget in
all sampled rows with rival enabled. Time the 12 rows and four controls
on 20 games starting at 8,921,000,320 with one pinned CPU. Both limits
are strict. Dashes indicate a latency rejection or earlier elimination.
Times are p95 milliseconds. Win columns are cumulative on identical deals.

| Row | Serving | First pick | /96 | /192 | /384 | /640 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All champions | — | — | 24 | 48 | 96 | 160 |
| pair | 38.49 | 1118.25 | — | — | — | — |
| triple | 115.43 | 1181.05 | — | — | — | — |
| fast_pair | 35.82 | 497.74 | 25 | 51 | 97 | 160 |
| fast_triple | 65.87 | 658.44 | — | — | — | — |
| L01 | 28.62 | 330.73 | 29 | 56 | 106 | 169 |
| L02 | 28.60 | 576.11 | 20 | — | — | — |
| L03 | 33.74 | 537.84 | 23 | — | — | — |
| L04 | 27.26 | 502.15 | 22 | — | — | — |
| L05 | 29.95 | 535.54 | 26 | 46 | — | — |
| L06 | 33.35 | 286.59 | 26 | 51 | 89 | — |
| L07 | 32.38 | 318.52 | 17 | — | — | — |
| L08 | 28.15 | 498.36 | 18 | — | — | — |
| L09 | 36.44 | 293.65 | 25 | — | — | — |
| L10 | 29.15 | 510.17 | 30 | 51 | — | — |
| L11 | 37.67 | 311.19 | 27 | 48 | — | — |
| L12 | 28.49 | 284.01 | 27 | 52 | 98 | 169 |

Pair combines tile and rival_blend. Triple adds rollout_12. The fast
versions use the reduced reply budget and the fast triple also reduces
samples to 2. Only fast_pair survived timing among the controls.

Six single-thread workers played 3,456 candidate games on prefixes of
160 reused boards from 8,921,000,000. Each board has four rotations
and an all-champion reference. Share identical actions across rotations,
cloning state and RNG on any disagreement. League workers recorded
7,785 CPU seconds (2.16 hours, excluding timing and startup). Keep the
top half of the sampled rows rounded up each stage and retain the
eligible control. Ties favor declaration order, controls first.

L01 gained 57 and lost 48 matched wins. L12 gained 65 and lost 56.
Both finished at 26.41%, a 1.41 point improvement. **No finalist reached
the two-point target** of 173 wins. The incumbent appears near optimal
within this small screen. Early elimination and sampling noise could
hide a better configuration. The predeclared fallback was fast_pair,
with 40 gains and 40 losses.

## Frozen settings

| Finalist | Top k | Samples | Prior | Temp. | Close gap | Draft | Defense | Tile | Rival |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **fast_pair** | 3 | 5 | 0.08 | 1 | 0.045 | 0.008 | 8 | On | Reduced |
| L01 | 3 | 5 | 0.077083 | 1.0625 | 0.026667 | 0.007 | 8 | On | Off |
| L12 | 4 | 3 | 0.10625 | 1.104167 | 0.043333 | 0.010333 | 7 | On | Off |

Use `CONTROLS["fast_pair"]` from `catan.rl.joint_search` with the champion
weights. It preserves the champion's numeric settings and adds tile plus
the 50% rival blend with two finalists, two reply sites and one path per
table. Simulated finish search stays off.

## Next experiment

Learn a correction to the opening scores from the full rival forecast
on separate boards. For each of the top three sites, predict the change
in value from simulating rival replies using the original draft and
heuristic table scores, predicted return sites and their disagreement.
Measure agreement on changed first picks and timing on held-out boards
before a new independent gate. This targets the expensive step directly.
The present match cannot separate reduced forecast quality from tile
effects, and the difference across seats is too noisy to tune by seat.

## Reproduction

Use the repo CPU venv with the test and RL extras, a readable v3a-combined
and a new output path. These commands repeat known seeds. The original
confirmation added `--publish`. Do not use a replay as independent evidence.

~~~powershell
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
.venv\Scripts\python.exe -u -m catan.rl.joint_search --output runs/joint-repeat
.venv\Scripts\python.exe -u -m catan.rl.joint_audit screen --output runs/joint-repeat --workers 6
.venv\Scripts\python.exe -u -m catan.rl.joint_audit confirm --output runs/joint-repeat --workers 6
$env:PYTEST_ADDOPTS = "--basetemp=runs/joint-tests-$([guid]::NewGuid().ToString()) -p no:cacheprovider"
.venv\Scripts\python.exe -m pytest -q
~~~

`JointSearch` extends the existing frozen configuration. A new checkpoint
opts in via `search.joint=true`. Its extra settings are for the serving
planner only. Existing SearchConfig dictionaries retain their old fields.
The v6 teacher and portable loader have no new preset. Publication checks
the selection, hashes, both match counts and both timings before creating
a new directory, then compares reloaded weights and settings before making
best.pt visible.
