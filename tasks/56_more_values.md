# Task: more_values (`rl_v12`), a value network from twice the games

The Hard AI `v11a-turns` judges positions with a network taught by 1.9 million positions from Hard AI games (`docs/hard_values.md`,
`docs/serve_values.md`). `tools/value_size.py` showed that each doubling of the games still lowers its error by about 0.9 thousandths, while bigger
networks and longer training do not help. So the PC collects again: `runs\run-more-games.cmd`, 38 hours in all, until about 2026-12-26 06:00 laptop time.

## Build (laptop, while the PC collects)
A tool next to `tools/hard_values.py`, with its rules fixed in the file before the first fit:
1. Fit on every game with the same recipe (5 passes, one seed in 12 chooses). Starts: `value-final.npz` and the HeuristicBot-taught network.
   Load with `value_size.load`: `hard_values.load` needs twice the memory, and 3.8 million positions take 13 GB. The PC has 31 GB of memory and a 12 GB
   graphics card, so the positions no longer fit on the card. Keep them in memory and send batches.
2. Optional second arm, only if it is chosen on the choosing games: teach one network the average of several fits. Averages gained 0.3-0.5 offline.
3. Go on only if the new network has less error than `value-final.npz` on the held-out games, with the whole 95% interval above zero.
4. Match: one seat with the new values against three **v11a-turns**, 1,200 fresh boards x 4 seats, bar 26.5%. Opponents and the first network must
   come from `checkpoints/v11a-turns`; `turn_plan_match.BASE` still loads v7a-trader.
5. After a pass, `release_gate --candidate checkpoints/v11a-turns/best.pt --values <new>` on unused seeds. `_prepare` replaces the old `values`; add a
   test for that.

Never write over `runs/hard_values/value-final.npz`, `final.json` or `match.json`.

## Verify
A smoke run on the laptop, then the full suite in parallel parts. The laptop's pinned p95 must stay below 50 ms (v11a-turns: 48.1 ms for builds).
