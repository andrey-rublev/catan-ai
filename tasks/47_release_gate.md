# Task: release_gate

Read `AGENTS.md`, `docs/v7_trader_gate.md`, `docs/serve_tuned.md` and the decision section of `docs/rl_v8.md`. Skim other docs
only when needed. You own a new `catan/rl/release_gate.py`, `tests/release_gate/`, `docs/release_gate.md`, and the one model
constant in `catan/server/soak.py`. Do not edit any other file under `catan/`, `web/`, `checkpoints/` or `tasks/`. Do not contact
the PC, and do not work on the Colonist bridge. **Keep this small: about 5% of this week's Codex budget is left.** Reuse the
board, scoring, timing and journal code of `v7_trader_gate.py` by importing it; no new abstractions beyond what is needed.

## Why
v7a-trader is the Hard AI since 2026-12-23 (1,274/4,800 = 26.54% vs 3x v6a-trader, lower bound 25.31%; 54.75% vs heuristics).
The PC is now tuning trade and planner settings (v8a) on **v6a-trader** weights, against **v6a-trader**. If it passes, that says
nothing yet about playing v7a-trader. The best candidate is then probably v8a's settings on v7a-trader's weights, which nobody
has tested. `v7_trader_gate.py` is fixed to one run and one opponent, so a general gate is missing.

## Build
1. `python -m catan.rl.release_gate --name <out> --candidate <best.pt> --candidate-sha <sha> --champion <best.pt> --champion-sha <sha>
   --seed <start> --workers N [--settings <v8 run folder>] [--smoke]`. Both sides are released trader checkpoints, with or without
   `trade_settings`, built exactly as the app builds them. Refuse a wrong hash, and refuse candidate = champion with no settings.
2. `--settings` takes the frozen selection of a finished v8 run and puts its settings on the candidate's weights. Verify the
   selection as `tuned_install.py` does, but the weights may differ from v6a-trader, and the v8 run need not have passed (record
   whether it did). Tensors must stay identical to the candidate's.
3. The decision rule stays the one in `docs/v7_trader_gate.md`: 4,800 games vs three champions with a Wilson lower bound above
   25%, 2,400 paired games vs heuristics with at most 24 fewer wins than the champion, and both p95 values below 50 ms. Write the
   rule, hashes and seeds before play, journal one board per file, resume after interruption, and refuse changed inputs.
4. On a pass, write a verified `runs/<out>/best.pt` that the Torch and portable loaders accept. Never touch `checkpoints/` or
   `HARD_ORDER`. Smoke runs can never pass.
5. `catan/server/soak.py` names v6a-trader as its model: make it follow the first entry of `HARD_ORDER`.

## Verify
- Default production seeds start at 1,700,000,000,000; smoke and tests use 1,700,100,000,000 and up. Do not play production seeds.
- Laptop smoke with v7a-trader vs v6a-trader, and with synthetic v8 settings on v7a-trader: interrupt, resume, and compare with an
  uninterrupted run. With base settings, the composed candidate must play exactly like plain v7a-trader on two whole games.
- Tests: file names unique in the whole repo, under 30 seconds in total, skip cleanly without checkpoints.
- `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider` passes with plain default options.

## Done when
`docs/release_gate.md` has the two exact PC commands (a plain candidate such as v9a, and v8a settings on v7a-trader), the
checkpoints they need, test results and what is unverified. Make no strength claim. End with a one-paragraph summary.
