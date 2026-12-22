# Task: v7_trader_gate

Read `AGENTS.md`, `docs/rl_v7.md`, `docs/serve_trader.md` and `catan/rl/trader_install.py`.
You own `catan/rl/v7_trader_gate.py`, `tests/v7_trader_gate/` and `docs/v7_trader_gate.md`. Do not edit any other file. Reuse
existing public code (match boards, cache, export, worker pool, Wilson, timing, checkpoint writing) by importing it.
Keep this task small: about one hour of laptop time, one new module.

## Why
PC run `v7a` (a larger 512x4 net trained by expert iteration) ends tonight. Its built-in confirmation only plays the old
`v3a-combined` with player trading off. The current Hard AI is `v6a-trader`: v6a weights plus the `selective` search negotiator.
Periodic checks of v7a so far total 4,903/19,200 = 25.54% vs 3x v3a-combined, and 2,205/8,400 = 26.25% over the latest seven.
v6a itself scored 27.13% in that same match-up. So we need one fair, unattended match with trading on.

## Build
`python -m catan.rl.v7_trader_gate --run v7a --workers 28`, to be run on the Windows PC straight after v7a finishes:

1. Require `runs/v7a/summary.json`, and take the candidate from `runs/v7a/selected.pt`. Check that it exports to the same model
   tensors as the generation frozen in the summary, as far as the files left on disk allow. Note that `selected.pt` is written
   whether or not v7a's own confirmation passed: gate it either way, and record that outcome in the report. If v7a selected
   generation 0 (its starting point), write a "skipped" result and exit 0.
2. Attach `trade_search="selective"` to the candidate and keep its serving planner settings unchanged. The control is
   `checkpoints/v6a-trader/best.pt`, SHA-256 `c0ce3b8f2ac05c8c6056a59b01fedff3fa9baafa81d36f1ee34601dc49fc4e6b`. Verify that digest
   first. This checkpoint is the only extra file the PC needs. In particular do not require `runs/serve-trader-40` or
   `runs/trade-search-39`, which are absent there.
3. Write the rule (hashes, seeds, thresholds) before the first game. Trades on, all four seats rotated on every board:
   - 4,800 games vs 3x v6a-trader. Pass needs a 95% Wilson lower bound above 25%.
   - 2,400 games vs 3 heuristics for the candidate and for v6a-trader on the same boards. Pass needs candidate wins of at least
     control wins minus 24.
   - Pooled trade-decision p95 and build-decision p95 each under 50 ms on one pinned core, after the pool has exited.
4. Fresh seeds from 1,300,000,000,000 upwards, disjoint from each other. v8 reserves 1,000,000,000,000 to 1,299,999,999,999.
5. Output folder `runs/v7a-trader/`: rule, per-board journal, atomic `result.json`. After a reboot the same command resumes from
   the journal without replaying or changing finished boards. If `result.json` exists, print it and exit 0. A changed input
   must raise an error, not silently restart the match.
6. On a pass write `runs/v7a-trader/best.pt` in the format of the v6a-trader checkpoint, so it can be copied to
   `checkpoints/v7a-trader/best.pt`. Reload it and compare tensors, planner settings and negotiation mode. Never install
   anything and never edit `HARD_ORDER`.
7. A `--smoke` option: a few boards on a separate seed range and output folder. It can never pass or write a checkpoint.

## Verify
- A smoke run on the laptop using a stand-in v7 run folder that you build under `runs/v7-gate-smoke/` (for example from a
  checkpoint in `runs/v7-smoke/`), including one interruption and resume that gives the same board winners as an
  uninterrupted run.
- Tests in `tests/v7_trader_gate/` with file names unique in the whole repo: pass rule at the boundaries, seed separation,
  resume, changed-input error, generation 0, smoke never passes. Skip cleanly when a local checkpoint is missing.
- `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider` passes with plain default options.

The real v7a output is not available yet. Do not play the reserved gate seeds, do not contact the PC, and do not start any
PC job.

## Done when
`docs/v7_trader_gate.md` states briefly how to run it, the rule, the seed ranges, the measured smoke throughput with a PC time
estimate, how to install a pass, and what is unverified. End with a one-paragraph summary.
