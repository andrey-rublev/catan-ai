# Task: serve_values, a Hard AI with a separate value network

**Start only if the final `rl_v11` match passed** (`runs\hard_values\match.json` on the PC, at least 26.5%). If it missed, delete nothing, mark this task
as not needed in the roadmap and move on. The laptop's early match (`runs/early_values`) does not start it.

Read `docs/hard_values.md`, `docs/release_gate.md` and `docs/serve_tuned.md` first.

## Why
The match uses a bot put together in `tools/value_refit.py` (`trader`): v7a-turns' own network ranks moves in the main phase
(`planner.main_policy`), and the new network gives every value and ranks everything else (`planner.weights`). The app, the portable build and the release
gate can only load one network. A second one costs no time: 40.3 ms p95 against 41.0 ms for today's (2,818 builds, one laptop core).

## Build
1. `best.pt` may hold an optional `values` state dict of the same architecture; `hard.npz` holds the same arrays under a prefix, and its manifest gets a
   new version. Old checkpoints and manifests must load, play and serialize exactly as before. Refuse missing, extra or misshapen arrays.
2. `TradeBot` sets up `weights` and `main_policy` as `value_refit.trader` does. Every place that builds a bot must pass the second network on, or
   refuse it: silently dropping it would serve another AI than the one measured. Places: `portable.py`, `agent.py`, `trading.py`, `league.py`,
   `v8_play.py`, `v10_policy.py`, `release_gate.py`. Search for `cpu_weights()` to find any others.
3. `release_gate --values <value.npz>` puts the network on the candidate, with its hash in the rule, in the style of `--turns`.
4. Coach, game review and puzzles: use the new values for win chances. The saved puzzle set stays as it is.

## Verify
- The served bot, Torch and portable, chooses the same move as `value_refit.trader()` on every decision of at least four whole games.
- v7a-turns' own decisions do not change on the same games.
- The Windows build grows by about 8 MB; report the real size.
- The full suite passes, in parallel parts.

## Then
Run the release gate against the Hard AI of that day (v7a-turns today: candidate and champion are both `checkpoints/v7a-turns/best.pt`, plus `--values`).
Play the 7,200 games on the PC, where nothing starts by itself after a passed match, and take the p95 times on one pinned laptop core. Install only if
every condition of the gate holds, then rebuild the Windows app and run `packaging/play_check.py`.
