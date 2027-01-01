# Regret map · task 71

**Finished on 2026-12-31: no kind meets the rule, so nothing is built from it.**
`catan-regret-map` played all 6,000 source games and 262,760 pairs in 25.1
active hours, exit code 0. Positive numbers mean that the alternative won more
often than Hard's own move in the decisions selected on the other deals.
Brackets are the corrected intervals.

| Kind | Pairs | Repeat % | Wins per 100 decisions | Wins per 100 games |
|---|---:|---:|---:|---:|
| first | 4,800 | 32.9 | +1.23 [-0.27, +2.83] | +1.23 [-0.27, +2.83] |
| second | 4,800 | 18.4 | -0.79 [-1.92, +0.38] | -0.79 [-1.92, +0.38] |
| robber | 28,800 | 18.0 | -0.30 [-0.70, +0.11] | -1.59 [-3.67, +0.56] |
| knight | 14,392 | 18.7 | -0.05 [-0.60, +0.53] | -0.12 [-1.56, +1.37] |
| build | 43,200 | 20.0 | -0.25 [-0.60, +0.10] | -2.28 [-5.42, +0.86] |
| road | 28,800 | 21.2 | -0.06 [-0.48, +0.38] | -0.44 [-3.57, +2.84] |
| answer | 57,600 | 13.7 | -0.13 [-0.32, +0.07] | -6.78 [-17.14, +3.50] |
| offer | 57,600 | 13.6 | -0.01 [-0.13, +0.11] | -0.35 [-4.06, +3.34] |
| discard | 22,768 | 24.7 | +0.17 [-0.19, +0.54] | +0.68 [-0.74, +2.15] |

How to read it:

- The rule asks for a lower end above 0 and at least 1.5 wins per 100 games.
  No lower end is above 0. The largest estimate is the first settlement, +1.23.
- The upper ends rule out a gain of 1.5 for the second settlement, robber,
  knight and build rows, for this alternative and this way of selecting.
- The first settlement, road, answer, offer and discard rows still allow a
  gain of 1.5 or more. Trade answers are by far the widest.
- It only tests swapping one move for Hard's own runner-up. It does not say
  that Hard plays these decisions perfectly, and a better judge of positions
  could still choose differently in many places at once.

Changed on 2026-12-30, before its first game: the players are today's
Hard (v12a-taught) instead of v11a-offers, everywhere below. A trial of
the five pilot games on the PC (`runs/regret_map/pilot3`) took 169 CPU
seconds a game, so the target is 1,200 cycles, 6,000 source games, chosen
from that time and not from outcomes. The rest of the protocol stands.
No file under catan/rl, catan/engine or catan/bots may change while it runs.

```powershell
.venv\Scripts\python.exe -B -u -m tools.regret_map --workers 22 --cycles 1200 --hours 30 --out runs/regret_map/full
.venv\Scripts\python.exe -B -m tools.regret_map_analysis --out runs/regret_map/full
```

## Protocol fixed before the first game

Play four installed portable v11a-offers with the current native library,
room opening limits and trades on. Give each seat its own trader, skipping
forced moves as in task 70. Count every eligible occurrence by seat in
each source, including games with zero. Sample uniformly without replacement
across all four seats within each source and kind. No conditioning on what
happens next. An intervention changes one engine action. All subsequent
choices belong to fresh Hard seats. No card purchases as either intervention,
no new playing policy and no selection by predicted value outcomes.

| Kind | Hard's alternative | Planning occurrences per seat | Pairs needed | Sample slots per five sources |
|---|---|---:|---:|---:|
| First settlement | Next site in the final opening forecast | 1 | 4,707 | 1 |
| Second settlement | Same, on the return | 1 | 4,707 | 1 |
| Robber | Next joint tile and victim by Hard's threat rule and robber score | 5.8 | 158,322 | 6 |
| Knight | Before rolling versus roll now, when both legal and Hard picked one | 3 | 42,358 | 3 |
| MAIN build | Best different direct build type or pass among road, settlement, city, pass | 8 | 301,207 | 9 |
| Road site | Best other edge when placing a road, including setup and free roads | 6 | 169,429 | 6 |
| Answer | Opposite of accept or decline when both legal, leaving confirmation to owner | 12 | 677,715 | 12 |
| Offer | Best scored proposal versus Hard's ordinary move without proposing now | 30 | 4,235,713 | 12 |
| Discard | Next resource in Hard's policy order per nonforced card | 5 | 117,659 | 5 |

For builds require Hard to choose a listed type. Compare different types,
even when the same position also permits comparing road sites. For MAIN
restrict Hard's tactical checks, policy shortlist, adaptive race and whole
turn planner to allowed first moves, preserving subsequent steps in its
plan ranking. Setup and free roads use the usual restricted chooser.
Use the released shortlist, blends, deterministic streams and tie order.
For offers use the best expected gain actually scored including nonpositive
scores when Hard abstains. Omit turns with no ranked proposal, or a buy
as the ordinary move. Use the source trader's public reply history.
Neither actual hidden hands, deck, future rolls nor evaluation deals enter
the alternative. Keep all nine kinds. The units are engine decisions, so
multiple offers, discards or builds in a turn can contribute.

Use four fresh independent deals per selected decision. Import
`branches`, `step` and `finish` from task 70. For a pending reply strip
the negotiation temporarily for the sampler, condition hidden resource
hands on ability to pay the outstanding proposal and earlier acceptances,
restore public fields and verify the actor's view. Clone the deal, including
the theft stream. Supply identical dice by roll index, including a forced
initial roll when the other side plays a knight. Use four independent fresh
traders per branch. They lack the source traders' reply memories. Count only
actual terminal wins for the actor. Draws count as zero.

### Estimation and decision rule

Let A and B be the mean paired win differences (second minus Hard) on
deals 1–2 and 3–4 respectively. Keep Hard on ties. Score each decision
as (1[A>0] B + 1[B>0] A)/2. Report the percentage with a strict lead
on both halves and the percentage of half leads repeated on the other
half. These are observable replication rates. Four deals cannot identify
the true fraction of positions with positive expected advantage. Also
report the half selection rate. The procedure needs simulated finishes
unavailable in ordinary play.

Within each sampled source and kind weight its sample mean by its eligible
count. Pool over scheduled sources by total eligible count. Multiply gain
by 100 for wins per 100 decisions and by observed frequency across all
sources (total count / four times source games) for wins per 100 games.
This assumes additive gains without interaction or changes in exposure.
Do not sum rows. Compute percentile intervals with 20,000 resamples of
entire source games within each of the five fixed schedule slots, sharing
draws across rows. Use two-sided Bonferroni 95% family coverage over nine
kinds per metric (tails 0.025/9). The only build criterion is **lower
corrected endpoint above zero and point estimate at least 1.5 wins per
100 games**. One look after validating every block of the full run.

### Precision and allocation

Task 70 had 206 discordant pairs out of 7,040 with 226/1,760 switches.
Ignoring the small squared mean gives 206/(4×226) = 0.228 second moment
conditional on switching. Its two-deal switch rate was 313/1,760.
Allow a factor of two for correlated reciprocal scores, giving a planning
variance per pair of 0.08105. For 80% probability of clearing zero at
1.5 wins per 100 games, approximate pairs by
ceil(0.08105139 × (2.77292 + 0.84162)² × (frequency / 0.015)²).
This plans for significance alone. At exactly the point cutoff even a
precise unbiased estimate clears that cutoff only about half the time.
Different discordance, clustering and weighting can change power.

Use the opening counts, published side-move rates, prior trade volumes and
round planning assumptions for the other frequencies above. Millions of
pairs are infeasible. Allocate roughly in proportion to the square root of
needs (rounded frequency, capped at 12 slots per cycle to retain opening
coverage, with one extra MAIN build slot to reach 55 decisions per cycle).
This compresses the extreme requirements while favoring common decisions.
Distribute slots evenly over five games, rotating the offsets across kinds,
and take all when fewer exist. Repeat the same cycle for the pilot and
full run. Expect low power in frequent rows. A miss cannot rule out 1.5.
Fix full cycles from pilot elapsed time only, with a time reserve. Each
atomic block is one source with all its paired games. Resume missing IDs
only. Freeze collector inputs and check at block boundaries. Stop on
mismatch. No analysis on a partial prefix or on pilot outcomes.

### Seeds and pilot

Inclusive allocations use base 2,890,000,000,000 for the laptop pilot,
2,895,000,000,000 for the full run. In each part source i uses offset i,
sampling 1,000,000+i, and pair j within source i uses 2,000,000+256i+4j
for dealing, the next for dice and the next for reply conditioning.
Reserve at most 1,000,000 sources per part. Bootstrap offset 300,000,000
in the full part only. New tests use 2,899,000,000,000–2,899,999,999,999.
Keep installed internal search streams and existing suite fixtures intact.
Pilot one five-source cycle on five single-threaded laptop workers, at most
90 minutes, for speed, memory, shapes and variance only. No comparisons
or changes to kinds or alternatives from its outcomes.

## Laptop check on 2026-12-28

The first attempt in `runs/regret_map/pilot/` failed during alternative
selection for source 1. The heuristic assumes pass is in its move list.
It now always has that fallback. When pass is outside the comparison,
abstaining gives no candidate its heuristic bonus. The legal choices and
ranking rule stay fixed. The four other blocks from that attempt are
excluded. Peak private allocation approached 1.32 GB per worker, so the
collector also reclaims cycles between fresh traders after each pair.

Repeated the same five pilot seeds from scratch in a separate directory.
The failed attempt took about 13 minutes and the completed cycle took
464.13 seconds, well within 90 minutes combined.

```powershell
.venv\Scripts\python.exe -B -u -m tools.regret_map --pilot --workers 5 --hours 1 --out runs/regret_map/pilot2
.venv\Scripts\python.exe -B -m tools.regret_map_analysis --pilot --out runs/regret_map/pilot2
```

All five files validated. The blocks contained 12, 11, 11, 10 and 10
decisions. Each had four pairs of winner IDs per decision, with null
reserved for a draw. All nine kinds occurred. One discard slot was
unfilled. The total was **54 decisions, 216 pairs, 432 finishes**.
Pooled variance of the raw paired differences was 0.14574. Four times
the sample variance of the reciprocal decision scores was 0.01336,
an approximate per-pair variance before weighting and clustering.
Only five independent tables contributed. Keep the predeclared planning
variance and allocation. No pilot effect estimates enter the full run.

The five single-threaded workers used 1,926.63 CPU seconds combined,
8.92 per pair including sources and ranking. Wall speed was **1,675
pairs per hour** on five workers. Windows process samples every 15 seconds
recorded a maximum peak working set of 402 MB and peak committed memory
of 421 MB per worker. The 26-worker projection is 11 GB. Reserve 16 GB
for the parent, allocations between samples and longer runs.

## Full run for the orchestrator

Use the same installed native library and portable v11a-offers. After
the current jobs finish, the three new tool files must be on the PC
alongside this version of tools/buy_or_wait.py and tools/next69.py.
From the laptop at the repository root, submit once.

```powershell
.venv\Scripts\python.exe tools\pc_queue.py --pc add catan-regret-map ".venv\Scripts\python.exe -B -u -m tools.regret_map --workers 26 --cycles 720 --hours 19.9 --out runs/regret_map/full && .venv\Scripts\python.exe -B -u -m tools.regret_map_analysis --out runs/regret_map/full" --cpu 26 --ram 16 --hours 18 --note "Compare nine Hard decisions using paired finishes and report wins by kind"
```

The queue defaults to this project's folder on the PC. No GPU.
At the measured wall rate, 720 cycles take 464.13 × 5 × 720 / 26
seconds, **17.85 hours**, allowing about two hours for speed variation.
Collection has a 19.9 active-hour limit, leaving six minutes of the
20 hours for analysis. The clock checkpoints at each batch of completed
blocks and around every ten seconds, so an abrupt stop can lose a few
seconds of accounting. Idle queue time is excluded. The estimate assumes
equal per-worker throughput across machines. There is no PC timing yet.

The fixed 3,600 sources allow 158,400 pairs at most, about 155,520 if
the pilot fill rate holds. The slot ceilings in protocol order are
2,880, 2,880, 17,280, 8,640, 25,920, 17,280, 34,560, 34,560 and 14,400
pairs. **Every ceiling falls short of its planning target.** The test
can detect larger gains or gains with less variance. A negative result
alone would be weak evidence against building a particular idea.

The pilot used source offsets 0–4, sampling 1,000,000–1,000,004 and
the deal/dice/conditioning offsets given by the formula above within
2,000,000–2,001,182. The full run reserves source offsets 0–3,599,
sampling 1,000,000–1,003,599, paired streams within
2,000,000–2,921,502 and bootstrap 300,000,000 relative to its own base.
The new fixtures use offsets 0, 1, 4–82 (strides of four with up to
two following seeds), 100–101, 200 and 1,000,000–1,000,003 relative
to 2,899,000,000,000. The last seed is for the synthetic scale check.
Generated fake records use no game seeds.

### Recovery and reporting

The queue can restart the same command. Source ID determines the board,
sample, pair seeds and file. A stop during a block leaves the previous
complete files in place. A temporary file is overwritten on retry. Only
the active clock depends on interruptions. The rule manifest binds the
model and metadata, tool code, Python and NumPy versions, and the files
under catan/rl, catan/bots and catan/engine except bytecode caches. Each
worker checks before and after its block. The full lock includes the
analysis. Stop on changed inputs, missing files or exhausted time.
Never shorten the target based on outcomes.

After the run, check queue exit status and runs/queue/catan-regret-map.log.
Only a successful collection triggers the analysis. It checks the
manifest, completion marker, all IDs and shapes, writes
runs/regret_map/full/summary.json and prints the table. To reprint it
from the same environment, run the second command after the double
ampersand on its own. Entries are estimate [lower, upper]. A repeat
percentage with no half leads is undefined. Resamples with no denominator
are omitted for that metric. Remaining work is to review this one table
and apply the declared threshold. No match or deployment follows here.

## Verification

The 11 tests in [tests/regret_map](../tests/regret_map) cover hidden
hand swaps, deck and future RNG changes, opening and road rankings,
binary trade decisions, payable pending offers, paired deals and eight
identical rolls after a knight in either branch, and independent traders.
They also check interrupted collection against uninterrupted block files,
changed inputs, missing or damaged records, whole-game weights and
resampling, a planted gain of two wins per 100 games, pure noise and
the exact build thresholds. A separate synthetic check processed 3,600
sources, 158,400 pairs and 20,000 bootstrap samples in 2.8 seconds.

The full suite ran in four parallel parts. Initially 173, 170, 246 and
243 passed, with six skips and three failures in the local queue tests.
The sandbox returned empty JSON for the Windows process list. All 17
queue tests passed on retry with local process access. Counting each
test once gives **835 passed, 6 skipped, no unresolved failures**.
Arguments and logs are in `runs/regret_map/testlogs/`.

Review on 2026-12-28: those four lists had left out `tests/student`. A second full run over every
test folder, in eight parts on a busy laptop, gave 834 passed, 6 skipped and one failure, the browser test of
the paused bridge, which timed out and passed when run alone.
