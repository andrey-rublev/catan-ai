# Trader release gate

Run from the repo root in PowerShell, one process per output name. Both
examples need `checkpoints/v7a-trader/best.pt` as the current champion.
The commands use separate production ranges. Neither was run on the laptop.

## Plain v9a against v7a-trader

Requires a finished v9a release at `runs/v9a/best.pt`. The expected digest
comes from the frozen selection in `runs/v9a/summary.json`. If v9a produced
no best.pt, this example has no candidate.

~~~powershell
.venv\Scripts\python.exe -m catan.rl.release_gate --name v9a-vs-v7a --candidate runs/v9a/best.pt --candidate-sha (Get-Content -Raw runs/v9a/summary.json | ConvertFrom-Json).sha256 --champion checkpoints/v7a-trader/best.pt --champion-sha fced05d89fad4fc2b9dc09f720d78c9c475239ca86ca20e55da7acb0938b0081 --seed 1700000000000 --workers 28
~~~

## v8a settings on v7a-trader against unchanged v7a-trader

Requires only the v7a-trader checkpoint and the finished, non-smoke
`runs/v8a/summary.json` and `runs/v8a/selected.json`. The gate checks the
original v6a-trader digest in the freeze, the recorded code digest, the
winning finalist and the recomputed selection hash. It records the original
confirmation in `rule.v8.passed` and accepts either boolean. It needs no
v6a or v8 checkpoint. Only the candidate gets the decoded trade and planner
settings. Both sides keep the same v7a tensors.

~~~powershell
.venv\Scripts\python.exe -m catan.rl.release_gate --name v8a-on-v7a --candidate checkpoints/v7a-trader/best.pt --candidate-sha fced05d89fad4fc2b9dc09f720d78c9c475239ca86ca20e55da7acb0938b0081 --champion checkpoints/v7a-trader/best.pt --champion-sha fced05d89fad4fc2b9dc09f720d78c9c475239ca86ca20e55da7acb0938b0081 --settings runs/v8a --seed 1700000010000 --workers 28
~~~

## Decision and recovery

With trading enabled, all three [v7 checks](v7_trader_gate.md) must pass.

| First seed | Games | Requirement |
| --- | --- | --- |
| Start | 1,200 boards x 4 seats against three champions | 95% Wilson lower bound above 25% (at least 1,259 wins) |
| Start + 2,000 | 600 boards x 4 seats per model against three heuristics | At most 24 fewer wins than the champion on identical boards and seats |
| Start + 3,000 | 20 uncached candidate games after the match pool exits | Trade and build p95 each below 50 ms on one pinned core |

The default start is 1,700,000,000,000. With `--smoke`, omit `--seed` for
1,700,100,000,000 or supply a higher start. Smoke uses four head boards,
two paired boards and two timing games. It cannot pass or write a best.pt.

Repeat the same command after interruption. Under `runs/<name>/`, `rule.json`
pins code, input hashes, seeds and thresholds before play. The gate reuses
atomic `boards/<seed>.json` entries and restarts an incomplete timing batch.
Changed inputs require a fresh name and unused seeds. A pass publishes the
tested candidate as `best.pt` with its SHA-256 in `result.json`. The gate
checks Torch and portable loading before play. It never installs a model or
changes `HARD_ORDER`. Soak now selects its first entry.

## Search settings and a shared computer

`--rounds N` sets the rounds played before a position is judged and `--limit N` the points from which on a player is left out of trades. The limit is
saved as `trade_settings` version 2, which only `offers2` and `offers3` take; it changes our side, not the model of how rivals answer.

`--shared` is for a computer that other jobs slow down. The timer then also times the champion on the same games, and each p95 may be at most 1.9 times the champion's
instead of below 50 ms. Such a pass does not show that the candidate is fast enough: that needs an idle laptop core (45 ms p95).

## Laptop verification

~~~powershell
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/release_gate
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
~~~

Three focused tests passed in 9.62 seconds. Two whole games starting at
1,700,100,020,000 matched plain v7a-trader on every focal action with
base settings. Synthetic passing scores exercised publication, tensor
equality and both loaders.

The full suite passed on rerun in 399.84 seconds with 445 passed, five
skipped and one Starlette deprecation warning. Only TMP and TEMP were
redirected to `runs/rg-tests` for that invocation. On the first run,
`test_finished_game_is_archived` saw a history response without scores.
The saved replay validated afterward and the test passed in isolation.
The cause remains unresolved.

With three workers, I injected KeyboardInterrupt after the first committed
board in each smoke and reran the CLI. Both resumed with five boards left,
preserved the first file's hash and modification time and matched all 32
winners of their respective uninterrupted references. Neither wrote best.pt.

| Start | Candidate | Champion |
| --- | --- | --- |
| 1,700,100,000,000 | v7a-trader | v6a-trader |
| 1,700,100,010,000 | v7a-trader with synthetic v8 settings | v7a-trader |

The synthetic freeze used normalized margin +1, risk -1, temperature +1
and a failed confirmation. These checks establish reproducibility only.
Real v8a and v9a inputs, PC timing, abrupt power loss and production
play remain unverified. No production seeds were played.
