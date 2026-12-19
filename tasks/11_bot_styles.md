# Task: bot_styles

Read `AGENTS.md`, `docs/bots.md` and `docs/rl_v4.md`. You own `catan/bots/` (additive only: HeuristicBot must behave exactly
as before for the same seed), `catan/rl/league.py` (additive), `tests/bot_styles/` and `docs/bot_styles.md`.

## Why
Every AI so far was trained and tested against one opponent style (HeuristicBot) plus copies of itself. People play
differently. We need a varied opponent pool for training and for honest evaluation.

## Build
1. Write at least 5 distinct, reasonable bot styles as parameterised variants or new classes, registered by name. For example:
   - ore/wheat city rusher
   - road and longest-road builder
   - development-card and largest-army player
   - port and trade specialist using bank and harbor trades
   - aggressive robber user who targets the leader
   - cautious or balanced player

   Each must be clearly different in its measured statistics, and each must beat RandomBot by a wide margin.
2. A `--field` syntax in `catan.rl.league` (or a new `catan.rl.gauntlet`) runs a candidate against mixed fields drawn from these
   styles, with matched seeds and rotated seats, and reports per-style win rates with Wilson intervals.
3. Run and record in the docs, on 1000+ games each:
   - each style vs 3×HeuristicBot
   - the current Hard AI (`checkpoints/v3a-plus/best.pt`) vs 3 random styles from the pool
4. Tests: each style is deterministic per seed, always plays legal moves and finishes games, the registry works, and HeuristicBot is unchanged.
