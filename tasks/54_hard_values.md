# Task: hard_values, the `rl_v11` run (Claude until Codex resets, then Astra)

Read `docs/symmetry.md` and the last sections of `docs/value_probe.md` first. Build and test on the laptop, then run on the PC.

## Why
Better values are worth a lot (`docs/value_probe.md`), but values taught by HeuristicBot playouts won no games. Learn from games finished by Hard AIs
instead. One finish per position is the cheapest useful label.

## Do
1. `tools/hard_values.py`, reusing `value_refit.py` and `value_gaps.py`. Play Hard AI games. At each turn take a few of the turns the search would
   keep, play one round as the search does, and let four `v7a-trader` seats (trades on, no turn plans) finish each reached position once, on freshly
   dealt hidden cards. Save the position, the winner and the present value. Resumable per game.
2. Time it on the laptop first: finishes per second, and how many positions the PC would label in 6 and in 20 hours. The estimate is 800,000 in 20.
3. Fit a separate value network with a random symmetry per position and pass. Compare two starts: today's network and `runs/value_gaps/value.npz`.
4. Fix the rules in the file before the first training game:
   - **Stop after 6 hours** unless the fit has lower squared error than today's network on held-out finished games, paired, 95% interval by game above
     zero. Single winners are noisy, so work out how many held-out positions that needs. Also report `value_gaps/value.npz` on them: it says
     whether HeuristicBot playouts taught anything true about Hard AI games.
   - If it goes on: up to 20 hours in all, refit, then 600 boards x 4 seats against three of the Hard AI of that day, with `fast` turn plans. Bar: 26.5%.
   - If that passes: serving support for a separate value network, then the release gate.
5. Write the PC launcher so that a stop at 6 hours starts v10a by itself. It must resume after a reboot.

## Rules
- Public information only. Fresh seeds from 2,500,000,000,000. No change to serving code or old checkpoints before the match passes.
- Do not deploy to the PC while v9a, its gate or the value refit is running (they should end late on 2026-12-24).
- Do not judge a value network by HeuristicBot playouts again.
- Write `docs/hard_values.md` whatever the result.
