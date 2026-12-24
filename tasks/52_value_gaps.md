# Task: value_gaps (Claude until Codex resets, then Astra)

Read `docs/value_probe.md` first. Laptop only.

## Why
Better estimates of whole turns are worth about 99 win points per 100 turns, but a value network refitted on single positions learned 15% of its
error and gained nothing in games. Choosing a turn needs the difference between turns of one position. Train on that directly.

## Do
- Collect groups: at each turn, about 5 of the kept turns on the same hidden world and dice, each played out by HeuristicBots on shared worlds.
  Pairing removes much of the noise. Start from `collect` in `tools/value_refit.py`.
- Fit the separate value network on the differences within a group plus the plain target, so its level stays right. Keep the 0.54 share.
- Judge learning by the share of the true within-group error explained on held-out games, with playout noise removed, for the present network, the
  existing `runs/value_refit/value.npz` and the new one. Draw a learning curve at 1/4, 1/2 and all of the data.
- Only if it clearly beats `value.npz`: 60 fresh games offline, then one match of 600 boards x 4 seats against three `v7a-turns`. Bar: 26.5%.

## Rules
- Fix the rules in the file before the first training game. Public information only. Fresh seeds from 2,480,000,000,000.
- Do not deploy to the PC while v9a, its gate or the value refit is running. No change to serving code or old checkpoints.
- A new network must also fit the time limit: p95 has under 2 ms to spare on the laptop.
- Add the result to `docs/value_probe.md` whatever it is.
