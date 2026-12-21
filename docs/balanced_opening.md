# Balanced opening forecasts

**Keep v3a-search2.** The candidate won 622 of 2,400 games against three
champions (25.92%, 95% Wilson interval 24.20–27.71%). It needed 642 wins
to put the lower bound above 25%. No checkpoint was installed.

## Confirmation

The [audit](balanced_opening.json) records the search settings, source
checkpoint digest and counts. Six CPU workers played one game per candidate
seat on each of 600 fresh boards from 8,317,000,000 to 8,317,000,599,
reusing the boards for both fields with player trades disabled. The gate
counts draws as non-wins. The per-game Wilson intervals are nominal because
rotations of the same board can correlate.

| Three opponents | Wins | Rate | 95% Wilson interval | Gate |
| --- | ---: | ---: | ---: | --- |
| v3a-search2 | 622/2,400 | 25.92% | 24.20–27.71% | Failed, lower bound must exceed 25% |
| HeuristicBot | 1,163/2,400 | 48.46% | 46.46–50.46% | Passed, rate must reach 46% |

Neither field had draws. After the league workers exited, the serving timer
ran 20 games against heuristics from 8,317,002,400 on one pinned logical CPU
with single-thread BLAS and PyTorch. Across 1,007 non-forced `NeuralBot.act`
calls the mean was 15.56 ms, **p95 was 16.52 ms** (passes the strict 50 ms
limit), and the maximum was 348.60 ms. This excludes loading and transport.
The two settlement choices per game account for less than 5% of calls,
so the overall p95 can hide expensive openings.

## What changed

`SearchConfig(balanced_opening=True)` enables a settlement forecast that
varies the dice schedule with the public board. The tested preset starts from
v3a-search2 and changes just this flag. The network, setup roads, and play
after setup are unchanged. Older checkpoints default to the original behavior.

The original forecast uses the same random stream for a given seat's first
pick across boards. For example, the seat-zero schedule contains 12 sixes
and 19 eights in 130 rolls, though both sums have probability 5/36.
On board 8,316,001,000 the new schedule contains 44 sixes and 43 eights in
312 rolls. These counts describe the simulated dice, independent of the
real game's dice.

The planner keeps the best seven draft scores and adds up to three sites
ranked by production, with extra weight on grain and ore. It finishes setup
against both draft-aware and heuristic opponents. Each table gets twelve
paths. Sort the 36 dice pairs by sum and split them into twelve groups of
three. Each roll uses one pair from each group, shuffled across paths. Each
complete three-roll block uses every pair once across the paths. This
introduces dependence between rolls in a block. The forecast approximates
early play and does not alter engine probabilities.

All sites at a table face the same rolls and deck orders. Theft randomness
cannot shift the dice. The trained value head evaluates the acting player's
fourth main phase. Terminal outcomes count directly. The mean value receives
the original 0.008 times draft score. The maximum work per settlement rises
from 70 to 240 continuations.

## Choice comparison

On 16 other boards starting at 8,316,001,000, all seats followed v3a-search2
during setup. At each settlement decision I also queried the candidate on
that same position. These comparisons measure changes in behavior only.

| Pick | Same site | Different site from top seven | Added site |
| --- | ---: | ---: | ---: |
| First | 45 | 17 | 2 |
| Return | 52 | 12 | 0 |

## Next experiment

Test a bounded search for guaranteed wins before pruning main-phase and free
road moves. The champion checks immediate wins but can miss a winning sequence
of two or three moves. Search builds, bank trades and deterministic card plays
from public information. Stop at chance events, use a node budget and fall
back to the champion if there is no proven win. Gate independently on fresh
boards.

I checked 40 separate four-champion games starting at 8,316,002,000. At
non-forced main and free road decisions with at least seven points, I looked
for a win within three actions from a reconstructed public state. The check
excluded dice rolls, card draws and robber moves. Counting once per turn, I
found 47 turns with a winning sequence. Nine ended without a win that turn,
and in four cases the seat later lost. This small diagnostic does not measure
the win rate of a new policy.

One reproducible case is seed 8,316,002,004 on turn 50. Zero-based seat 1
had eight points and traded grain for wool. Seat 2 won on turn 55. I replayed
the alternative on a clone of the actual position. Building edge 15, trading
grain for brick and building edge 21 (action IDs 20, 223, 26) immediately
won at ten points for seat 1.

## Reproduce

Run from the repo root with the test and RL extras and a readable
`checkpoints/v3a-search2/best.pt`. The example uses a separate seed range.
Use a new output name each time.

```powershell
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
.venv\Scripts\python.exe -m catan.rl.balanced_opening --seed 8318000000 --workers 6 --output docs/balanced_repeat.json
.venv\Scripts\python.exe -m pytest -q tests/next16 tests/balanced_opening
```

Only add `--publish` for a fresh confirmation. A passing run with that flag
creates `checkpoints/v3a-balanced/best.pt` and its audit metadata. An existing
destination directory blocks publication.

The sandbox denied access to
pytest's usual temporary directory and cache. To reproduce the full suite
with a fresh temporary directory in PowerShell, use

```powershell
$testRoot = Join-Path $env:TEMP ("catan-balanced-" + [guid]::NewGuid().ToString())
$env:PYTEST_ADDOPTS = "--basetemp=$testRoot -p no:cacheprovider"
.venv\Scripts\python.exe -m pytest -q
```
