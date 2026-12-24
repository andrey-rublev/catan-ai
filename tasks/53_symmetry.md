# Task: symmetry (Claude until Codex resets, then Astra)

Read the last sections of `docs/value_probe.md` first. Laptop only.

## Why
The board has six rotations and reflections that keep the harbours in place, and no training here has used them. The Hard AI's network gives answers
about 4 points apart for the same position turned or mirrored. That is error whatever the true value is, so removing it needs no playouts by weak bots.
Better values taught by HeuristicBot playouts did not win games, so this target is the next one to try.

## Do
1. Fix the rules in the file first. Give one seat the present network averaged over the six symmetries, for values and for the policy (its actions must be
   turned back), with `fast` turn plans, against three `v7a-turns`: 600 boards x 4 seats. Bar: 26.5%. Ignore the time limit here, but report p95.
   `symmetries()` in `tools/value_gaps.py` gives the input columns.
2. If it passes: teach one network the averaged answers (no outcomes or playouts needed, so data is cheap), check it plays as well, fit it in the
   50 ms limit and run the release gate.
3. If it misses: the network's inconsistency costs nothing in games. Say so, and leave symmetry as extra training data only.
4. Either way, write the `rl_v11` brief: values from games between Hard AIs, not HeuristicBot playouts, with a random symmetry per training position.
   Work out first how many games that needs; Hard AI playouts cost far more. Compare it with starting v10a.

## Rules
- Public information only. Fresh seeds from 2,490,000,000,000. No change to serving code or old checkpoints before step 2.
- Do not deploy to the PC while v9a, its gate or the value refit is running.
- Write `docs/symmetry.md` whatever the result.
