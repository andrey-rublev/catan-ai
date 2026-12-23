# V7 trader gate

## Result on 2026-12-22

**Passed. v7a-trader is the four-seat Hard AI.** The gate ran once on the PC on
generation 352 of v7a. The win totals were recounted from the 1,800 raw board files.

| Focal player vs three opponents | Wins | Rate | 95% Wilson | Wins by seat 0-3 |
| --- | ---: | ---: | ---: | --- |
| v7a-trader vs v6a-trader | 1,274/4,800 | 26.54% | 25.31-27.81% | 340, 334, 290, 310 |
| v7a-trader vs heuristic | 1,314/2,400 | 54.75% | 52.75-56.73% | 329, 334, 318, 333 |
| v6a-trader vs heuristic | 1,275/2,400 | 53.13% | 51.13-55.11% | 299, 314, 324, 338 |

Trade and build p95 were 11.1 and 14.0 ms on one pinned PC core. The head-to-head
total happens to equal v6a-trader's own confirmation total; the seeds, seat
splits and weights differ. Without trading, v7a had missed its own gate against
v3a-combined (1,240/4,800 = 25.83%, lower bound 24.61%), so the gain is small.
The checkpoint SHA-256 is
`fced05d89fad4fc2b9dc09f720d78c9c475239ca86ca20e55da7acb0938b0081`.
These seeds are spent.

Run one instance from the repo root after `runs/v7a/summary.json` appears.
The only extra input is `checkpoints/v6a-trader/best.pt` with SHA-256
`c0ce3b8f2ac05c8c6056a59b01fedff3fa9baafa81d36f1ee34601dc49fc4e6b`.

~~~powershell
.venv\Scripts\python.exe -m catan.rl.v7_trader_gate --run v7a --workers 28
~~~

The gate records v7's original confirmation in `rule.v7_passed` and tests
`selected.pt` either way. Generation zero produces a skipped result. The
summary hash identifies the full training checkpoint. When retained, that
file must match the hash and export the same tensors and planner as the
selection. Any surviving generation and selection NPZs must also match.
Without a generation file or its export, only the recorded identity, update
number and any selection export can be checked.

## Decision

Both models keep their planners and use selective negotiation. Trading is
on. Each match board rotates the focal player through all four seats.
All three checks must pass. Seed endpoints are inclusive.

| Field | Seeds | Requirement |
| --- | --- | --- |
| Three v6a-traders | 1,300,000,000,000–1,300,000,001,199 | At least 1,259 of 4,800 wins, giving a nominal 95% Wilson lower bound above 25% |
| Three heuristics | 1,300,000,002,000–1,300,000,002,599 | On the same 600 boards, candidate wins at least control wins minus 24 out of 2,400 each |
| Candidate timing | 1,300,000,003,000–1,300,000,003,019 | Pooled trade and build p95 each strictly below 50 ms |

After the match workers exit, a single pinned worker rotates the candidate
seat across 20 games against heuristics. Non-forced calls with trade actions
count toward trade timing. Calls without a pending offer count toward build
timing, so proposal opportunities can count toward both.

Restart the same command after interruption. Under `runs/v7a-trader/`,
`rule.json` freezes inputs, code, seeds and thresholds before play. Each
`boards/<seed>.json` commits one board atomically, including both players'
heuristic rotations where applicable. Resume rejects changed inputs and
plays only missing boards. An interrupted timing batch restarts as a unit.
A completed `result.json` is printed immediately on rerun.

Only a pass produces a verified `runs/v7a-trader/best.pt`. For manual
installation, check its SHA-256 against `checkpoint_sha256` in the result
and copy it to `checkpoints/v7a-trader/best.pt`. Making it the default
is a separate release step described in [Serving the selective trader](serve_trader.md).
The gate never installs a model or changes `HARD_ORDER`.

## Laptop verification

~~~powershell
.venv\Scripts\python.exe -m catan.rl.v7_trader_gate --run v7-gate-smoke --workers 3 --smoke
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
~~~

The full suite finished with 423 passed, one skipped and one Starlette
deprecation warning in 330.77 seconds. The shell used a local temporary
directory under `runs/v7-gate-smoke/` for `TMP` and `TEMP`.

Smoke writes to `runs/<run>-trader-smoke/` and cannot pass or produce a
checkpoint. Its head, paired and timing seeds start at 1,300,001,000,000,
1,300,001,002,000 and 1,300,001,003,000 and span 4, 2 and 2 seeds respectively.

I copied generation 2 from `runs/v7-smoke/` into `runs/v7-gate-smoke/`,
interrupted after the first board and resumed. Its hash and timestamp stayed
unchanged. All 32 winners matched an uninterrupted reference run. Three
workers took 37.46 s for the reference matches (0.85 games/s). The two
timing games took 2.11 s, with trade/build p95 of 19.0/23.2 ms. Scaling the
match rate from 3 to 28 workers gives about 20 minutes for 9,600 games.
Allow roughly 20–40 minutes including timing if parallel efficiency is
50–100%. This is a small-sample estimate. Actual PC throughput, physical
reboot recovery, the real v7a selection and the production gate remain
unverified. No production seeds were played.
