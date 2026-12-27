# Strong rivals in the final comparison

**Stopped after the count on 2026-12-27.** The stronger rival model missed
Hard's actual turns more often. Its mismatch rate was **4.92 percentage
points higher** (paired 95% interval 2.65–7.23). It did change enough
committed moves to clear the frequency threshold, **1.142 per player-game**
(0.992–1.300). Both checks were required.

No opt-in playing bot, timing run or match followed. The reserved screen
range below remains unused. No win rate, latency p95 or release conclusion
can be inferred from this probe. Hard remains v11a-offers. The shared
library and checkpoints were left alone.

## Results

The 60 saved games cover 240 player-games. Intervals in the tables are
95% whole-game percentile intervals. Counts are observed totals, with
uncertainty reported on the corresponding rates. The prediction gap is
heuristic minus strong, so a positive gap would favor the proposed rival.

| Actual turns compared | Heuristic mismatch | Strong mismatch | Paired gap in percentage points |
|---|---:|---:|---:|
| All MAIN turns | 1,757/4,082 · 43.04% (40.64–45.39) | 1,958/4,082 · 47.97% (46.57–49.36) | −4.92 (−7.23 to −2.65) |
| No completed exchange | 1,143/3,468 · 32.96% (30.73–35.23) | 1,344/3,468 · 38.75% (37.26–40.25) | −5.80 (−8.48 to −3.13) |

Completed exchanges cannot explain the direction of the result. Removing
them leaves the same excess of 201 misses. The comparison measures whole
turns, including purchases and bank trades. It does not isolate contested
sites or awards, or tell us whether either rival's decisions win more games.
In particular, the rival makes a single value-based choice while real Hard
can negotiate and replan after each move.

| Final comparison measure | Count | Per player-game | Share of finals |
|---|---:|---:|---:|
| Reached final | 3,156 | 13.150 (12.108–14.204) | |
| Different finalist, including a switch to or from the incumbent | 339 | 1.413 (1.229–1.604) | 10.74% (9.73–11.77) |
| Different committed move | 274 | 1.142 (0.992–1.300) | 8.68% (7.89–9.49) |
| Distinct turns with a different move | 257 | 1.071 (0.929–1.221) | |

The frequency rule uses the point estimate. Its interval includes one.
Changing the winning plan can leave the first move unchanged. The count
measures decisions on Hard's trajectory, with no counterfactual moves fed
back into the game. Raw records and the summary are under
`runs/strong_futures/count/` and `runs/strong_futures/count.json`.

## Stop rule for the count

Run 60 fresh four-Hard games with player trades, room openings and independent
v11a-offers histories. Let ordinary Hard actually play. Count changes to its
committed move at final comparisons that reach play, including later decisions
in the same turn. Also report changed finalist identities and distinct turns
with a changed move. Stop below one changed move per player-game.

At the first MAIN of every turn, predict the whole remaining turn from the
acting seat's observation with each rival model. Compare multisets of actions
to ignore ordering and passes. Count confirmed exchanges as misses for both
models since neither negotiates. Ignore failed offers. Also report the subset
without completed exchanges. Require the lower endpoint of the paired 95%
interval for heuristic minus strong mismatch rate on all turns to exceed zero.
Resample whole games 10,000 times, recomputing ratios of totals.

## Conditional match rule

Only if both checks pass, freeze one candidate using time alone for settings.
Play that candidate against three v11a-offers with player trades, the room
opening restriction and one bot per seat. Use 600 fresh boards, seeds
2,840,000,100,000 through 2,840,000,100,599 inclusive, rotating the candidate
through all four seats. Count focal wins, including draws in the denominator.
One look at the end. Pass at 636 wins in 2,400 games (26.5%). No variants on
these boards. Report both a Wilson interval over games and a percentile interval
resampling boards with all rotations together. Neither changes the rule.
Report p95 even if it exceeds 50 ms. No release gate.

## What the probe changes

`tools/strong_futures_count.py` records the actual v11a-offers search calls in
each worker. The bot gets the original scores. Skip tactical shortcuts,
searches stopped before a final, and planner results superseded by an offer.
Keep the earlier halving rows for the surviving columns and replace only
the final 48 rows. The incumbent starts with Hard's single move and lets
the heuristic finish its turn. Each of up to two challengers plays its
listed plan. Hard still requires a lead above both one percentage point
and one paired standard error. Check the reconstructed original move
against play and the final sampler state against the original stream.

`catan/rl/strong_futures.py` starts with the actor's public view. Recreate
each deal once and give each arm a clone and the same independent dice
stream. Use the existing heuristic rollout through each rival's roll,
discards and robber placement. At MAIN, collect just that seat's
`PublicView`. Batch identical observations once per seat and compare only
turns for the same observation. As in `action_cards.finish`, take a bounded
winning line if found, otherwise list up to 400 plans of up to four moves
with `native.turns`, retaining up to 64 by Hard's small ranker before the
value network chooses one. Resolve ties in listing order. Replay the
chosen reply on its own world. Use `native.rollouts` to finish the third
reply through the focal player's next MAIN. Score a terminal win directly.
The values choose actions only. They do not measure playing strength.

## Reproduction

From the repository root with the existing portable Hard and native library,
the count resumes from complete per-game records in `runs/strong_futures/count/`.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
.venv\Scripts\python.exe tools/strong_futures_count.py
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/strong_futures
```

Inclusive seed ranges for the count and its checks follow. The checkpoint's
own internal streams, the native listing stream and the existing test suite's
fixtures remain unchanged.

| Purpose | Seeds |
|---|---|
| Four-Hard games | 2,840,000,000,000–2,840,000,000,059 |
| Whole-game bootstrap | 2,840,000,300,000 |
| New tests | 2,840,000,400,000–2,840,000,400,002 and 2,840,000,400,004–2,840,000,400,005 |
| Public reconstruction and prediction, base plus four times turn plus seat, through turn 500 | 2,840,000,500,000–2,840,000,502,003 |

## Verification

Recounted the 60 distinct seed files and checked the paired totals. All
four new tests passed. They cover equal-size hidden resource and development
card swaps at the root and a rival, different deck and RNG states, agreement
with independent engine replay and single-view plan selection, the cap of
three finalists and a terminal draw.

The full suite ran in four parallel parts with one math thread each.
The first run had 741 passes, six skips and one failure. The local queue
test received an empty PowerShell process listing in the sandbox. All
eight queue tests passed in isolation with local process access. Counting
each test once gives **742 passed, 6 skipped, 0 unresolved failures**.
Arguments, logs and the retry are in
`runs/strong_futures/testlogs-20261227-085418/`.
