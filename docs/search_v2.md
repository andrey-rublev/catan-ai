# Search v2

The selected preset uses the v3a-plus settings with `forecast=True`. Only
opening settlement choices change. The extra work estimates the position
after the opening produces resources and opponents have had time to build.

## Serving audit

I froze forecast after screening and ran 2,400 games per field on 600 fresh
boards starting at 7,100,000,000. Both fields used all four seat rotations on
each board. No games were drawn. The nominal 95% Wilson intervals use the
requested per-game calculation. Rotations on the same board can correlate.

| Three opponents | Wins | Win rate | 95% Wilson interval | Requirement |
| --- | ---: | ---: | ---: | --- |
| v3a-plus | 720 | 30.00% | 28.20–31.86% | Lower bound above 25% |
| HeuristicBot | 1,164 | 48.50% | 46.50–50.50% | Rate at least 41% |

The pinned check from seed 7,100,002,400 measured 1,091 decisions in 20
games using the timing protocol below. Mean, p95 and maximum were **9.30,
15.41 and 131.17 ms**, within the respective 150, 400 and 2,000 ms limits.

The audit is at `runs/search2-forecast-7100000000/audit.json` and is mirrored
in `checkpoints/v3a-search2/best.json` and the new `best.pt` metadata. These
local artifacts are gitignored. Both input file digests remained unchanged.
All 36 published model tensors matched v3a exactly. After reload, all 209
non-forced decisions in four games from 7,110,000,000 matched v3a with the
selected settings applied explicitly.

## Development screens

All four variants used unchanged v3a weights, the v3a-plus rollout preset and one
opt-in flag. Each cell counts wins in 320 games against three copies of the
named opponent. Both fields and every row used boards 7,000,000,000 through
7,000,000,079, with the candidate in each seat once per board. Draws count as
non-wins. Latency covers non-forced `NeuralBot.act` calls against heuristics over
20 separate games from 7,000,000,320, rotating seats on successive boards.
The timing process was pinned to one logical CPU with single-thread BLAS and
PyTorch. Times exclude loading, queuing and transport.

| Variant | v3a-plus | HeuristicBot | Calls | Mean ms | p95 ms | Max ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| economy | 75 (23.44%) | 134 (41.88%) | 1,120 | 6.94 | 15.93 | 129.64 |
| adaptive | 82 (25.63%) | 152 (47.50%) | 1,084 | 5.36 | 15.75 | 50.14 |
| connect | 77 (24.06%) | 128 (40.00%) | 929 | 7.18 | 18.06 | 59.08 |
| forecast | 90 (28.13%) | 149 (46.56%) | 1,022 | 10.02 | 23.57 | 180.75 |

- **economy** credited the opening pair for supplying a city and army plan or
  an expansion plan, discounting surpluses by the available trade rates.
  It fell below parity head to head.
- **adaptive** used three shared worlds and continued to ten only for moves
  within 0.045 of the leading score when two or more qualified. It isolated
  dice from thefts and shared deck order. It had the lowest mean and the most
  heuristic wins, but only two wins over parity against v3a-plus.
- **connect** scored the road resources and distance between opening sites,
  then compared trail lengths, routes to other endpoints and expansion sites.
  It missed both strength targets.
- **forecast** reranked the top seven v3a-plus opening settlements. It finished
  setup against draft-aware and heuristic rivals, using the original draft
  policy for its own remaining picks. Each table used five paired continuations
  with common deck orders and a separate dice stream. Heuristics played to
  the root seat's fourth main phase. Terminal outcomes scored directly.
  Otherwise the root value net evaluated the position. The mean estimate
  received 0.008 times the original draft score. After setup the deployed
  decision rules were unchanged.

The existing rollout already cloned each sampled world for all candidates.
The dedicated dice stream in adaptive and forecast keeps later rolls aligned
even after different thefts. All simulated states come from the acting seat's
public snapshot. No history or live random stream is required.

I selected forecast by head-to-head wins among variants reaching 41% against
heuristics and meeting latency limits. Its screen interval was 23.48–33.29%.
Every head-to-head screen interval included 25%. The screens compare bundles
of changes and cannot identify a separate effect for individual features.

## Reproduce

Use the repo venv with the original v3a and v3a-plus `best.pt` files. The
following example uses new seed ranges. Each invocation reserves a new
`runs/search2-<variant>-<seed>` directory. Reuse the same screen boards across
variants and reserve a disjoint range for confirmation.

~~~powershell
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
foreach ($variant in 'economy','adaptive','connect','forecast') {
    .venv\Scripts\python.exe -m catan.rl.serving --search2 $variant --games 320 --seed 7200000000 --workers 6
}
.venv\Scripts\python.exe -m catan.rl.serving --search2 forecast --games 2400 --seed 7300000000 --workers 6 --publish-search2
.venv\Scripts\python.exe -m pytest -q tests/search_v2
~~~

Omit `--publish-search2` for evaluation alone. Publication checks both file
digests against the audit, reloads the staged checkpoint, compares every
parameter with v3a and verifies the embedded settings. It refuses an existing
`checkpoints/v3a-search2` directory. All new flags default off.

Publication stages files directly under `checkpoints` so they inherit the
same Windows permissions as other models. The existing search2 directory
and both files had inheritance restored. The server lists readable models
and automatically selects the newest `best.pt` it can open.

In a replay of the real checkpoints against three heuristics, all 233 v3a
and 194 v3a-plus non-forced choices matched the pre-change planner. The four
games per checkpoint rotated seats from 7,011,000,000. The tests also compare
old preset traces, replay decisions with resampled hidden information and
check the pairing of dice and decks across candidates.
