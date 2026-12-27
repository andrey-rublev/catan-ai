# Task 69 · Buying development cards and placing cities

**Stopped after the two probes on 2026-12-27.** Neither reached 348 wins.
Knowing the next development card came closest, six wins short. Hard stays
v11a-offers. The conditional public candidate, pinned timing and screen
were never started, so there is no candidate p95. No release gate, training
or PC contact.

## Match results

Each row covers one focal seat against three v11a-offers. The board interval
is primary because four games share an island, a random stream up to
divergence and often much of the same play. The game-level Wilson interval
is included for comparison. All intervals are 95% and marginal per probe.

| Privileged decision | Wins | Win rate | By board | Wilson by game | Needed |
|---|---:|---:|---:|---:|---:|
| Purchase timing | 342/1,200 | 28.50% | 26.58–30.42% | 26.02–31.12% | 348 |
| City site | 290/1,200 | 24.17% | 22.92–25.42% | 21.83–26.67% | 348 |

The purchase interval includes 29%. The fixed cutoff determines whether
to build, so uncertainty around a near miss does not trigger another run.
The city result is compatible with even play. Neither experiment measures
what an honest player could achieve with the same decision.

| Probe | Eligible decisions per focal game | Changed moves per focal game | Games with any change |
|---|---:|---:|---:|
| Purchase | 9,802 · 8.17 (7.91–8.43) | 2,638 · 2.20 (2.03–2.37) | 853 · 71.08% (67.92–74.17%) |
| City | 1,154 · 0.96 (0.92–1.01) | 312 · 0.26 (0.23–0.29) | 298 · 24.83% (22.42–27.33%) |

Counts are observed totals. Parentheses give whole-board intervals on
the corresponding rates. Each eligible decision compares the probe with
Hard on the **current** position, which may follow an earlier change.
Several decisions can occur in one turn. The purchase probe had frequent
opportunities to change play. The city rule could change only a site,
and left the entire game unchanged about three times in four.

## What would need new training

The most plausible remaining question here is when to spend the grain,
ore and wool on a development card instead of keeping them for a city or
settlement. The purchase result confounds timing with knowledge of the
draw. A public player cannot learn which card is next from a shuffled deck.
It would need to learn the return from buying **before** the draw.

A future training experiment could collect paired buy and defer branches
from the same public decision, resample unseen cards and future rolls
across pairs, share them within each pair, and finish with trading Hard
seats. Train a purchase policy on differences in actual wins with inputs
limited to the acting seat's observation. Split by source board and judge
the policy in fresh games. This would require new data and training.
Neither the present result nor a better offline fit warrants installation.
There is little evidence here for spending training time on city sites.

## Rules fixed before the first board

Run exactly two privileged probes. Use the installed portable v11a-offers with
its matching native library, player trades on, room opening restrictions and
a separate trader with its own reply history for each seat. On each board
rotate the probe through all four seats against three unmodified Hards.
Skip forced moves as in the action-card match. Share an identical game
prefix only until the first different action, then clone all seat histories
and the game. Neither probe has memory beyond Hard's.

Only intervene in MAIN after Hard has selected an ordinary move, with no
offer pending. Leave offers, responses, playing cards and tactical wins or
blocks alone. Keep the normal action in ties.

* **Purchase timing.** When a development card is affordable, peek at the
  top card. Buy a victory point or Monopoly immediately, preserving a
  chosen city below seven personal points. If Hard wants to buy a knight
  while already holding largest army or trailing the most knights played
  by at least two after counting its own held knights, defer that purchase.
  Instead take the first step of the highest-valued plan with just builds
  and bank trades, including passing, among Hard's ordinary list of up to
  400 plans of depth four. All other draws leave the move unchanged.
* **City site.** Only when Hard has decided on a city and has multiple
  legal sites, read the next twelve rolls from a copy of the game RNG.
  Stop at the first seven since theft consumes randomness. Count the
  extra production on each site at face value before that seven and
  use ordinary expected production for rolls after it. Ignore the blocked
  tile until the seven, then count all producing tiles. Pick the greatest
  total, preferring Hard's site then legal order on ties. Intervening
  knights can invalidate even the early preview. Leave the real RNG alone.

These are optimistic probes of accessible opportunities. Imperfect
policies with privileged information cannot prove mathematical ceilings.
Only actual wins count. For each kind use 300 fresh boards, 1,200 games,
one look at completion. Draws count as nonwins. Require **348 wins (29%)**.
Choose the most wins among qualifiers, purchase first on a tie. Stop if
neither qualifies. Otherwise specify one public version here before
building it. Freeze by time only and screen once on 600 fresh boards,
four rotations against three v11a-offers, requiring **636/2,400 (26.5%)**.
No release gate. Report nominal Wilson intervals and percentile intervals
with 10,000 resamples of entire boards, keeping rotations together, all
at 95%. The decision uses counts alone.

### Inclusive seed allocation

| Purpose | Range |
|---|---|
| Purchase | 2,860,000,000,000–2,860,000,000,299 |
| City | 2,860,000,010,000–2,860,000,010,299 |
| Conditional timing | 2,860,000,020,000–2,860,000,020,019 |
| Conditional screen | 2,860,000,100,000–2,860,000,100,599 |
| Bootstrap in the same order | 2,860,000,300,000–2,860,000,300,003 |
| New tests, reserved | 2,860,000,400,000–2,860,000,400,099 |

Keep the checkpoint's built-in search streams and existing test fixtures.
Only the two probe ranges, bootstrap seeds 2,860,000,300,000–2,860,000,300,001
and test seeds 2,860,000,400,000–2,860,000,400,003 were used. Timing,
screen and their bootstrap allocations are unspent.

## Running and checking the work

From the repository root, with the existing native library and portable
v11a-offers installed, the first command starts or resumes the probes.
Completed stages return their saved summary. Keep the saved records and
do not use these boards again to choose a rule.

```powershell
.venv\Scripts\python.exe -u -m tools.next69
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/next69
```

[The runner](../tools/next69.py) sets OPENBLAS_NUM_THREADS, MKL_NUM_THREADS
and OMP_NUM_THREADS to one before importing NumPy. Six workers saved
atomic board files under `runs/next69/{purchase,city}/`. The parent reads
results only after a stage finishes. The start clock persists across
restarts, with a ten-hour wall limit. The two stages together took 48 min
18 s by that clock. Other local Python jobs were active during part of
the run. The clock measures elapsed time for the experiment.

The audit checked all 600 seed files, rotation and count shapes, matching
winners for unchanged trajectories, and unchanged hashes of the frozen
inputs. The input manifest in `runs/next69/rule.json` has lock
`050287fb80cc4a423289c3b957ab1c183a650cf9945ab30b23b6936a7b45df43`.
The portable manifest identifies source checkpoint
`b160a707f504449c91adc6af72edcf7b09900537f7b7b89dfa2b828a972bfed8`.

The [six regression tests](../tests/next69/test_probes.py) cover hidden
resource and development hand swaps, deck and future RNG changes for an
ordinary seat, independent beliefs on a fork, privileged purchase choices,
preservation of the real RNG, comparison with four independent scripted
tables, draws and the inclusive cutoff. There is no new honest policy to
test. Both privileged rules live only in the experiment tool.

The full pytest suite ran in four parallel parts with one math thread
each. The parts initially passed 151, 161, 211 and 238 tests, with five
skips in the third and one in the fourth. The first part had one failure
in the local queue test. Windows denied access to the process list and
the test received empty JSON. All 11 queue tests passed on retry with
local process access. Counting each case once gives **762 passed,
6 skipped, 0 unresolved failures**. The exact arguments, output and
retry log are in `runs/next69/testlogs/`.
