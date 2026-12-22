# Task 40: combine the two new wins and serve them (name `serve_trader`)

Read AGENTS.md, tasks/ROADMAP.md, docs/trade_search.md (above all "Checkpoint and integration still needed"),
docs/portable_app.md, docs/coach_ui.md and the code in `catan/rl/trading.py`, `trade_search*.py`, `agent.py`, `model.py`,
`portable.py`, `catan/server/policies.py`, `catan/server/coach.py` and `packaging/build.py` first.

You run on the laptop (CPU only). You own `catan/server/`, `packaging/`, `catan/rl/portable.py`, `catan/rl/agent.py`,
`catan/rl/model.py`, new files `catan/rl/trader_install*.py`, `tests/serve_trader/`, `docs/serve_trader.md`, and output under
`runs/serve-trader-*`. You may adjust existing tests only where they pin the old default model name. In `web/`, touch only
text that names the Hard AI. Do NOT edit `catan/engine/`, `catan/bots/`, `catan/rl/v5*.py`, `v6*.py`, `v7*.py`, `search.py`,
`rollout.py`, `trade_search*.py`, existing checkpoints, or files under `runs/` that you did not create. The PC is training
v7a from its own copy of the repo; `model.py` and `agent.py` changes must stay backward compatible.

## Where things stand
Two independent improvements over `v3a-combined` were each confirmed once on fresh seeds:
- `checkpoints/v6a/best.pt`: new weights from expert iteration, same search preset. Trades off: 651/2400 = 27.13% vs 3x
  v3a-combined (Wilson 25.38-28.94%), 49.50% vs 3 heuristics.
- `checkpoints/v3a-trader/best.pt`: v3a-combined weights plus `trade_search="selective"`. Trades on: 728/2400 = 30.33% vs 3x
  the current TradeBot (28.53-32.20%), 56.08% vs heuristics against 51.63% for the current bot.

They have never been played together, and the app does not use the negotiator: `load_model` drops the `trade_search` field, and
`checkpoint()` in the server picks whichever readable `best.pt` is newest, so a file copy can silently change the Hard AI.
Today that lookup selects v6a with heuristic trading.

## Step 1: gate the combination
- Candidate: v6a weights and planner with the frozen selective negotiator. Do not retune anything.
- Trades on: 4800 games vs 3x v3a-trader, then 2400 vs 3 heuristics for both candidate and v3a-trader on the same seeds.
  All four seat rotations, fresh seeds from 9,900,000,000. Check that nobody has used them. Write the rule to disk first and
  confirm **once**.
- Pass: 95% Wilson lower bound above 25% vs v3a-trader, no more than 1 point worse vs heuristics, trade-decision p95 under
  50 ms, and trades-off actions identical to plain v6a.
- Pass: publish `checkpoints/v6a-trader/best.pt` with a script that never overwrites, and make it the Hard AI.
- Fail: `v3a-trader` becomes the Hard AI. Report the numbers plainly and do not run a second confirmation.
- Use at most 6 workers and about 3 hours of laptop CPU.

## Step 2: serve it
1. **Explicit default.** Replace the newest-file rule with one named default Hard AI in a single place, shared by server,
   portable export and packaging. Fall back to other readable checkpoints in a documented order if it is missing. Copying a
   file into `checkpoints/` must no longer change the default. An explicitly chosen model still works as today.
2. **Torch path.** Preserve and validate the optional `trade_search` metadata. In rooms with trades on, flagged models
   negotiate with search. Unflagged models, v5 models and rooms with trades off behave exactly as before. Keep the opening
   filter, the coach and the win-chance graph working.
3. **Portable path.** Export the same weights with the flag in the manifest. Old manifests load as unflagged. Update the
   packaged assets, and check that the torch-free build includes the negotiation modules.
4. **Play feel.** Hard now offers trades before builds as well as before ending a turn. Check in a real browser game that
   offers, replies, cancellations and playback stay readable and that nobody is stuck waiting on a prompt.

## Step 3: verify
- Torch and portable match the direct `TradeBot` action for action on at least 300 non-forced decisions with trades on
  (including replies, confirmations, several accepters and cancellation) and 300 with trades off.
- Measure latency inside a server room, not only for the direct bot.
- Build the Windows folder once, start it, play a few turns against Hard, and record its size and start time. If the sandbox
  prevents this, say so. Do not commit build output.
- Playwright check at 1440x900 and 390x844 with no console errors.
- Tests in `tests/serve_trader/` with module names that are unique in the whole repo. They must skip cleanly when a
  checkpoint is missing, because checkpoints are not in git.
- `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider` passes with plain default options.

## Done when
`docs/serve_trader.md` has the gate table with intervals, the default and fallback order, parity and latency results, how to
switch the Hard AI later, and what is unverified. End with a one-paragraph summary.
