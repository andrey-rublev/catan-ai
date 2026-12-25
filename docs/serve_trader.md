# Serving the selective trader

> Since 2026-12-25 **v11a-turns** is first in `HARD_ORDER`, ahead of v7a-turns, v7a-trader and v6a-trader. See [the value network](serve_values.md), [turn plans](turn_plans.md) and [the v7 gate](v7_trader_gate.md).

**v6a-trader passed the single confirmation and is the four-seat Hard AI.**
It uses v6a's unchanged 36 tensors and planner with the frozen selective
negotiator from v3a-trader. The torch checkpoint, exported arrays and
search settings were compared directly. The published checkpoint SHA-256
is `c0ce3b8f2ac05c8c6056a59b01fedff3fa9baafa81d36f1ee34601dc49fc4e6b`.

## Confirmation on 2026-12-22

A search of 2,982 local text files including tracked sources, tasks,
run records, logs and checkpoint metadata found the reserved seeds only
in the task brief. This cannot rule out unpublished experiments elsewhere.
The runner verified the previous freeze and wrote `runs/serve-trader-40/rule.json`
before playing. The head-to-head field used 1,200 boards from 9,900,000,000
through 9,900,001,199. Both heuristic fields used the first 600 of those
boards. All seats rotated on each board with trading enabled, room opening
restrictions and separate game RNGs. A deterministic action cache was
local to one board and one weight set, keyed by acting view and legal moves.

| Focal player vs three opponents | Wins | Rate | 95% Wilson | Wins by seat 0–3 |
| --- | ---: | ---: | ---: | --- |
| v6a-trader vs v3a-trader | 1,274/4,800 | 26.54% | 25.31–27.81% | 327, 294, 324, 329 |
| v6a-trader vs heuristic | 1,298/2,400 | 54.08% | 52.08–56.07% | 301, 331, 321, 345 |
| v3a-trader vs heuristic | 1,300/2,400 | 54.17% | 52.17–56.15% | 315, 310, 327, 348 |

There were no draws. The head-to-head lower bound exceeded 25%. The
heuristic difference of −2 wins (−0.08 percentage points) met the
predeclared floor of −24 wins. Wilson treats games as independent. Taking
the mean over rotations per board and using ±1.96 standard errors over
boards gives 25.31–27.77% head-to-head and −2.74 to +2.57 points for the
paired heuristic difference. The latter is too wide to establish a
one-point noninferiority margin with 95% confidence. The gate used the
observed difference.

After the six single-thread workers exited, one pinned core measured
non-forced direct `TradeBot.act` calls in 20 games from 9,900,002,400
against heuristics. Proposal opportunities include the planner even
when it builds or passes. Pooled p95 was **25.09 ms** over 1,198 calls
(limit 50 ms). Proposal, reply and confirmation p95 were 27.33, 8.96 and
18.76 ms over 872, 270 and 56 calls. All **594/594** focal actions in
the next eight games with trading off matched plain v6a.

The two match stages took 83.4 and 23.2 minutes of elapsed laptop time.
The three-hour budget was interpreted as elapsed time with up to six
workers. Summing worker process time gives 9.81 core-hours for the matches.
`head.jsonl`, `candidate.jsonl` and `audit.json` in the run folder contain
the rotations, results and gate checks. The one-shot command
`.venv\Scripts\python.exe -m catan.rl.trader_install` requires the original local freeze
and checkpoints. It refuses to reuse the run folder, publishes only on
pass, creates a new checkpoint directory and hard-links a verified pending
file to a previously absent `best.pt`. These seeds are spent.

## Selection and operation

The release order lives in `catan/rl/trader_install_config.py` in
`HARD_ORDER`. Automatic four-seat rooms and the coach try **v6a-trader →
v3a-trader → v6a → v3a-combined → v3a-search2 → v3a-plus → v3a**.
Each release tries Torch `best.pt` first, then its `hard.npz` and
`hard.json` pair. Other local `best.pt` files follow in sorted path order,
then Medium. Modification times only invalidate coach caches. They never
rank models. The standalone `checkpoint(None)` lookup returns the first
readable Torch file in that order. Explicit lobby paths must be readable
local .pt files. A missing or disallowed override and tables with fewer
than four seats use Medium. A readable override that fails to load can
still recover through portable Hard.

For a new release, install its checkpoint under `checkpoints/<name>/best.pt`,
move its name to the front of `HARD_ORDER`, re-export and rebuild, then
restart the server. Export and packaging target the first name explicitly
and require that source on the build machine. For a one-game override,
use **Hard AI model** in the lobby. The old newest-file instructions in
the coach and portable notes are superseded here.

~~~powershell
.venv\Scripts\python.exe -m catan.rl.portable
.venv\Scripts\python.exe -m catan.server --open
.venv\Scripts\python.exe packaging/build.py --dry-run
.venv\Scripts\python.exe packaging/build.py
.venv\Scripts\python.exe -m pytest -q -s tests/serve_trader
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
~~~

The optional `trade_search` field takes a policy name from `POLICIES`.
Absent or null means unflagged. Unsupported modes, learned trade heads
with a flag and flagged policies without search are rejected. Greedy
flagged play with player trading enabled uses the full room-filtered
menu. Opening offers stay suppressed through turn 12. Unflagged legacy
models, learned v5 trading, stochastic play and trades-off dispatch
retain their previous behavior. The planner stays accessible to the
coach and value estimates still use the same network.

## Room checks

The parity test ran two synchronized rooms against the direct bot on
boards from 1729, entropy from 42 and rotating Hard seats. Heuristic
opponents accepted whenever able to exercise partner selection. Every
non-forced focal decision matched on both backends. The trades-on sample
included 10 offers (one retry and six ahead of an ordinary non-pass
action), 10 accepts, 37 declines, eight confirmations, two cancellations
and four decisions with several accepters. The first coach picks for the
different trade actions matched as well.

| Room calls | Matched per backend | Torch p95 | Portable p95 |
| --- | ---: | ---: | ---: |
| Trading on | 301/301 | 35.25 ms | 34.59 ms |
| Trade opportunities within those calls | 199/199 | 30.35 ms | 26.79 ms |
| Trading off | 328/328 | 46.20 ms | 45.33 ms |

Timing covers `await Room.bot_move()` including worker dispatch, cloning,
legal moves, inference and applying the move. It excludes loading,
deliberate delays, transport and animation. The slowest trades-on calls
were 400 ms for Torch and 354 ms for portable. Measurements were made
after the gate workers exited. A busy host can be slower.

## Windows and browser checks

One Windows x64 build with PyInstaller 6.22.3 produced **70,193,431 bytes
(66.9 MiB)**. I used the installed web dependencies and isolated the output
from the previous distribution with
`packaging/build.py --skip-install --output-root runs/serve-trader-40`.
The executable is in `runs/serve-trader-40/dist/Tidehold/`. Keep the whole
folder together. First launch to successful HTTP response on localhost
took **2.90 seconds**, excluding browser startup. A restart took 2.37 s.
Archive inspection found NumPy, `trade_search` and `trade_search_value`
and no Torch modules. The packaged NPZ matched the export SHA-256
`110d6849902db3e5042f1d39879767037e287e33586ce2a53865a42746884af7`.

Playwright drove Chromium against the source server and the packaged
server with `--no-browser`, a private profile and a saved room on board
1729 with entropy 42. One human played three Hard opponents from turn
13 to turn 33. All three accepted an offer of two wheat for one sheep.
I cancelled, then accepted and declined incoming offers on later turns.
Two exchanges completed. The controls remained readable and playback
returned to the human without a stuck prompt. Both runs delivered
revisions 57–148 in order with no page or console errors. The first
packaged automation attempt waited for an absent End turn button.
Checking visibility before acting fixed the script, and the same build
completed the check. Screenshots at 1440×900, 768×1024 and 390×844 are
under `runs/serve-trader-40/{browser,packaged}/`. Browser checks do not
cover physical phones, assistive devices, other browsers or a clean
second Windows machine. Human acceptance rates were not measured.

The full suite finished with **396 passed, one skipped** and one
Starlette TestClient deprecation warning in 335.38 seconds. I ran the
pytest command above with process-local `TMP` and `TEMP` pointing to
`runs/serve-trader-40/tmp`. No pytest options were supplied through the
environment. The checkpoint-dependent parity tests ran on this machine
and skip when the release checkpoint is absent.
