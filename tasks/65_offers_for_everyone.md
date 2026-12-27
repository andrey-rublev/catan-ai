# Task 65: trade offers that fit Hard's time limit and every kind of rival

Read AGENTS.md, docs/offers.md (all of it), docs/release_gate.md and `catan/rl/offers.py` first.

## Where things stand (2026-12-26)
- Hard is `checkpoints/v11a-both`. The gate for `FastOfferSearch` (`trade_search="offers"`) **missed**: 1,405/4,800 = 29.3% against three Hard (a clear gain),
  but 37 fewer wins than Hard against heuristics (at most 24 allowed; margin about 51) and p95 of 51.7 and 60.7 ms (limit 50, timed while other tests ran).
- `tools/offer_medium.py`: the reply model, fitted on Hard's replies only, is overconfident about Medium (says 48% and 72%, real 27% and 40%).
- That exact bot must not be gated or timed for release again. This task builds a **different** candidate and judges it on fresh boards.

## Build
1. **A reply model for mixed rivals.** Collect real replies on new boards from Hard, Medium and the five styles in `catan/bots/styles.py`. Hold out whole games.
   Fit one model on all, and one that also learns within a game from the public replies it has seen from each rival (for example a per-rival correction that
   starts at zero). Report log loss and calibration per kind of rival. Choose by held-out loss averaged over the kinds, fixed before you look.
   It may use public information only; keep the hidden-hand swap test.
2. **Time.** On one pinned idle core, both p95 numbers must be at most 42 ms, measured as `catan.rl.release_gate` measures them, on boards of your own.
   Profile first. Builds are slower than Hard's as well, so look at what the offer search adds to a build decision. Prefer the same moves for less work.
3. Make it a **new trade mode** (for example `trade_search="offers2"`) that Torch, portable and the gate can load. Leave `"offers"`, `OfferSearch`
   and Expert's moves exactly as they are; `tests/expert_level` and `tests/offers` must keep passing.

## Judge
- Write the rule into `docs/offers2.md` before the first match game. One look at the end of each step.
- **Screen** on 300 fresh boards x 4 seats each: against three Hard at least 330/1,200; against heuristics at most 12 fewer wins than Hard on the same boards.
  Stop if either fails, and say so. Do not try variants on the screen's boards.
- If it passes, do NOT run the release gate. Leave the exact gate command (seed 2,760,000,000,000) in the doc; the orchestrator runs it on a quiet machine.
- Seeds: your own work uses 2,750,000,000,000 up to 2,759,999,999,999 only. State every range you use.

## Rules
- You may edit `catan/rl/offers.py`, `catan/rl/trading.py`, `catan/rl/trader_install_config.py` (the mode's name only, not `HARD_ORDER`), `catan/rl/release_gate.py`,
  `packaging/build.py` (data files only), new files `catan/rl/offer*`, `tools/offer*`, `tests/offers2/`, `docs/offers2.md`.
- Do not touch `catan/table/`, `catan/server/`, `web/`, `catan/engine/`, `catan/bots/`, `checkpoints/`, `tasks/ROADMAP.md` or the C source. Do not contact the PC.
- At most 6 worker processes, one math thread each. Resume long steps from files under `runs/offers2/`.
- Run the full test suite in parallel parts at the end. Do not commit.
- Finish with `docs/offers2.md`: what was built, every number with its interval, what failed, and what is left.
