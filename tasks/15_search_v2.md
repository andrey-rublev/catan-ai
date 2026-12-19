# Task: search_v2

Read `AGENTS.md`, `docs/rl_v3.md`, `docs/rl_v4.md` and `docs/rl_v4_fix.md`. You own `catan/rl/search.py`, `catan/rl/draft.py`,
`catan/rl/routes.py`, `catan/rl/serving.py`, new files under `catan/rl/` that you create, `tests/search_v2/` and
`docs/search_v2.md`.

Other agents are working in parallel:
- `catan/bots/` and `catan/rl/league.py` belong to the bot_styles agent.
- `web/` and `catan/server/` belong to the ui_polish agent.

Do not edit those. Old checkpoints and the current presets must behave exactly the same unless a new search option is set.

## Why
The Hard AI is `checkpoints/v3a-plus/best.pt`. It is v3a's network with the audited rollout search preset. It uses **about 4–7 ms per
move**, while the serving limit is mean ≤ 150 ms, p95 ≤ 400 ms and max ≤ 2 s on one CPU core. That is roughly 20× of unused
thinking time. The earlier "bigger budget" screens didn't help much (more samples or more top-k sometimes scored worse), so we
need *smarter* use of that time, not just more of the same.

## Build and measure
Try several ideas. Keep what measurably helps and document what didn't. For example:
1. **Progressive widening and adaptive budgets:** spend simulations on close decisions (small gaps between the top candidates) and
   finish obvious ones fast.
2. **Better world sampling:** more determinizations, weighted by how consistent they are with observed opponent behaviour. For example,
   discards, builds and robber choices tell you about their hands. Never use hidden state.
3. **Deeper continuations:** roll out past the next own turn with the fast policy, then use the value net at a fixed horizon. Compare this
   with going to the end of the game.
4. **Common random numbers** across candidates (shared dice and draws per world) to reduce variance in comparisons.
5. **Opponent modelling:** make rollout opponents the stronger policy rather than the heuristic, or mix the two.

For each variant, measure head to head against 3×v3a-plus on matched, rotated seeds, plus against 3×HeuristicBot. Screen with 320–640 games,
then confirm any winner on **2,400 fresh games** with a Wilson lower bound above 25% vs 3×v3a-plus, and no regression below 41% vs
heuristics. Also check one-core latency (pinned, single-thread BLAS).

If a variant passes, write a serving audit and publish it with a script (extend `catan.rl.serving`) as `checkpoints/v3a-search2/best.pt`: v3a
weights with the new embedded settings. It must never overwrite existing checkpoints. Use seed ranges not used before (start at
7,000,000,000).

Tests cover:
- Legality.
- Determinism per seed.
- No hidden-information leaks.
- Latency budget enforcement.
- Old presets unchanged.
