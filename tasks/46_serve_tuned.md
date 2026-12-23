# Task 46: load tuned trade settings in the app (name `serve_tuned`)

Read AGENTS.md, docs/rl_v8.md (mainly "Recovery and serving") and docs/serve_trader.md, then the code: `catan/rl/v8_policy.py`,
`v8.py` (selection and summary format), `trading.py`, `trade_search.py`, `trader_install_config.py`, `model.py`, `agent.py`,
`portable.py`, `catan/server/policies.py`, `coach.py`, `packaging/build.py`. Skim other docs only when needed.
**Keep this small: only about 7% of this week's Codex budget is left, and it has to last four more days.** Aim to use under 3%.

You own: `catan/rl/trading.py`, `trade_search.py`, `trader_install_config.py`, `model.py`, `agent.py`, `portable.py`, a new
`catan/rl/tuned_*.py`, `catan/server/policies.py` and `coach.py` (only if needed), `packaging/`, `tests/serve_tuned/`,
`docs/serve_tuned.md` and output under `runs/serve-tuned-*`. Do NOT edit any existing `v7*`, `v8*` or `v9*` module, `web/`,
`catan/engine/`, `catan/bots/`, existing `checkpoints/` folders or `tasks/`. Do not contact the PC. Do not work on the Colonist
bridge.

## Why
The PC run v8a tunes ten numbers of the Hard AI's negotiator and planner, with the v6a weights fixed. It starts tonight and ends
around 2026-12-23 evening. Today's loader accepts only named trade policies, so a pass with changed trade settings cannot be
installed (`needs_serving_changes=true`, no `best.pt`). Build the loader now, so that a pass can go live the same day. No tuned
settings exist yet, so this task makes **no strength claim** and changes no released behaviour.

## Build
1. A versioned `trade_settings` entry in the Torch checkpoint metadata and in the portable manifest, holding every TRADE value
   that `v8_policy.py` uses. Validate strictly: exact keys, finite numbers, integer fields, v8's bounds, known version. Reject
   anything else with a clear error. A checkpoint without the entry must behave exactly as today.
2. A tuned negotiator for serving that decides exactly like `v8_policy.TunedNegotiator` and does not pull experimental modules
   into the portable build. The five PLAN fields use the existing joint search settings.
3. Carry the settings through every path that builds a Hard bot: Torch, portable, server rooms, coach, post-game review, and
   the portable export. Trades-off play and room filtering stay as they are.
4. A one-shot installer, `python -m catan.rl.tuned_install --run <dir> --name <release>`, that takes a finished v8 run folder.
   Require `pass` in `summary.json`, recompute the selection hash from the recorded values, and check the source checkpoint's
   SHA-256. **Do not require the recorded code digest to equal the laptop's current source**: the run was made on the PC with
   older source. Record that digest instead. Write a new `checkpoints/<release>/best.pt` atomically and never overwrite one.
   It must not edit `HARD_ORDER`: print the line to change instead.

## Verify
- On at least six complete trades-on games on seeds from 1,600,000,000,000: every focal decision by the served tuned bot equals
  `v8_policy.build` with the same non-zero point, in Torch and portable. Use two different points. With the base settings, every
  decision equals released v6a-trader.
- Installer: a synthetic passing run folder installs and loads; a failed run, a wrong hash, a wrong source checkpoint and an
  existing destination are all refused. Test files must be unique in the whole repo and take under 45 seconds in total. Use
  temporary folders, and leave nothing in `checkpoints/`.
- Measure p95 of trade and build decisions once on one pinned core against v6a-trader, to show the loader adds no real cost.
- `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider` passes with plain default options, and
  `packaging/build.py --dry-run` still works.

## Done when
`docs/serve_tuned.md` has the metadata format, the exact install steps after v8a passes, parity and timing results, and what is
unverified (including that no real tuned run has been installed). End with a one-paragraph summary.
