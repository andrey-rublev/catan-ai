# Serving a passing v8 selection

Hard still defaults to v6a-trader. No real v8 result has been installed or evaluated.
The examples use synthetic points and make no claim about playing strength.

## Install after v8a passes

From the repository root, use the finished run folder (shown as `runs/v8a`)
with its original `summary.json` and `selected.json`. Keep the released
`checkpoints/v6a-trader/best.pt` in place. Choose a fresh directory name.
The run need not contain a checkpoint, even if `needs_serving_changes` is true.

~~~powershell
.venv\Scripts\python.exe -m catan.rl.tuned_install --run runs/v8a --name v8a-trader
.venv\Scripts\python.exe -m catan.rl.portable --checkpoint checkpoints/v8a-trader/best.pt
~~~

The installer requires `confirmation.passed` to be true and rejects smoke runs.
It recomputes the v8 freeze from the point and recorded PC code digest, checks
the selected finalist, selection file and summary hash, and verifies the source
bytes against the pinned v6a-trader SHA-256. It keeps the selection including
`code_sha256` in `metrics.v8`. The laptop source can differ. This checks
consistency and trusts the run's recorded gate result. It does not replay the gate.

The installer preserves all 36 tensors, reloads a temporary file and atomically
hard-links it to the new release's `best.pt`. Existing directories are refused.
To promote, replace the `HARD_ORDER` line in `catan/rl/trader_install_config.py`
with the line printed by the installer. Check that the dry run names the new
NPZ and JSON, rebuild the distribution and restart the server.

~~~powershell
.venv\Scripts\python.exe packaging/build.py --dry-run
.venv\Scripts\python.exe packaging/build.py
.venv\Scripts\python.exe -m catan.server --open
~~~

## Metadata

Torch and the portable manifest use the same two top-level entries.
The following example encodes base settings.

~~~json
{
  "trade_search": "tuned",
  "trade_settings": {
    "version": 1, "margin": 0.012, "risk": 0.55, "danger": 0.15,
    "allowance": 0.018, "partner": 0.35, "deficit": 0.004,
    "worlds": 6, "limit": 8, "floor": 0.35, "retry": 0.5,
    "income": 0.1, "dev": 5.0, "road": 2.0
  }
}
~~~

Version 1 requires exactly those keys. The planner uses `search.joint=true`
and the five decoded `search` values `prior`, `temperature`, `close_gap`,
`draft_weight` and `defense_vp`. The rest of the champion preset stays intact.
Both loaders check finite numbers against the inclusive decoded v8 endpoints
in `trader_install_config.py`. Version, worlds, limit and defense_vp require
integers. Booleans are invalid numbers. Other modes omit `trade_settings`.

Rooms, coach and review all create Hard through the existing server policy.
Greedy trades-on play uses the parameterized selective negotiator. Trades-off
keeps the checkpoint planner and skips negotiation. Opening filters are unchanged.
Only the installer and audit need the experimental v8 modules.

## Verification

~~~powershell
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/serve_tuned
$env:CATAN_TUNED_AUDIT = "1"
.venv\Scripts\python.exe -m pytest -q -s -p no:cacheprovider tests/serve_tuned
Remove-Item Env:CATAN_TUNED_AUDIT
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
~~~

The default regression stops at the first optional trade action for each
point. The full audit plays eight complete trades-on games from seed
1,600,000,000,000 with rotating focal seats and heuristic opponents that
accept when able. Each row counts all focal decisions including forced moves.
The two non-zero points set every normalized TRADE and PLAN coordinate to
the indicated sign. The coach's first pick was also checked on a trade
decision for each point.

| Seed offset | Reference | Torch matched | Portable matched |
| --- | --- | ---: | ---: |
| 0-2 | v8 +1 | 334/334 | 334/334 |
| 3-5 | v8 -1 | 323/323 | 323/323 |
| 6-7 | Released v6a-trader vs tuned base | 207/207 | 207/207 |

## One-core latency

Eight additional games from seed 1,600,000,000,100 used rotating seats
against three heuristics. I stopped an oversubscribed attempt and pinned
the benchmark to one core with single-thread BLAS and Torch. For each
non-forced focal decision I timed all three loaded Torch adapters on the
same room-filtered menu, rotating call order and advancing on the released
action. Trade covers menus with an offer or reply opportunity. Build covers
menus without a pending offer. As in v8, these categories overlap.

| NeuralBot.act p95 in ms | Trade (423) | Build (453) |
| --- | ---: | ---: |
| v6a-trader | 21.20 | 24.65 |
| Tuned base | 19.62 | 25.66 |
| Tuned changed | 20.14 | 25.39 |

The changed point used normalized margin and floor +1, risk and retry -1,
all others zero. It changed six of 579 actions. Base matched all 579.
The largest p95 increase was about 1 ms in this sample. Settings validation
runs only at load. These measurements exclude loading, networking and UI.
A single run cannot establish a precise overhead or predict the real
selection's simulation cost.

The new default tests took 13.04 s. They also cover invalid metadata,
failed confirmation, changed selection, wrong hash, wrong source, existing
destination and tensor equality. The full suite passed with 442 passed,
five skips and one Starlette deprecation warning. Only TMP and TEMP were
redirected to runs/serve-tuned-46/tmp for pytest. Packaging dry-run still
targets v6a-trader. A synthetic CLI install and export loaded in a fresh
portable process without importing Torch or v7-v9. No Windows executable
was built. Coach selection was sampled through the shared policy. Post-game
review was traced through that same advisor, without an end-to-end tuned
review or browser session.
