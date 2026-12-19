# Task: trading

Read `AGENTS.md`, `docs/engine.md`, `docs/bots.md`, `docs/ui.md`, `docs/rl.md` and `docs/rl_v4.md`. You own `catan/engine/`,
`catan/bots/`, `catan/rl/encode.py` and `catan/rl/agent.py` (compatibility only), `catan/server/`, `web/`, `tests/trading/` and
`docs/trading.md`. All existing tests must keep passing.

## Why
Our engine has no trading between players, but people trade constantly. A Hard AI that can't trade, or can't answer a trade, is
easy to exploit and feels incomplete.

## Build
1. **Engine:** player-to-player trades on your own turn, after the roll. The current player proposes giving X for receiving Y
   (keep the action space bounded: at most 2 cards per side, or a similar small set). Each other player accepts or declines, and
   the proposer confirms with one accepter. Limit proposals per turn (for example, 3) so games terminate. Public information
   updates correctly, since trades reveal cards. Rules are standard base game. Write it in your own words and code.
2. **Backward compatibility:**
   - New actions are appended after the existing 330 ids, or handled through a sub-phase with its own ids.
   - Old checkpoints (v1, v2a, v3a, v3a-plus) must still load and play. They never propose, and they automatically decline any offer
     (masking), unless a config enables trades.
   - `encode.py` and its observation size stay compatible for old models. Gate new features behind a version.
3. **Bots:** HeuristicBot and the styles (if `catan/bots` has them) get a sensible trade policy: propose trades that help them build
   soon, and accept trades only when they gain value and are not helping the leader. Keep the old no-trade behaviour available
   as an option for reproducibility.
4. **Web UI:** a human can propose trades to the AIs and answer AI offers, with clear UI, a log entry, and keyboard and mobile access.
   The AI players respond within the existing per-move time budget.
5. **Tests:**
   - Trade legality: cards owned, bank-neutral conservation, the per-turn limit, and public view updates.
   - Old checkpoints load and decline.
   - 2000 random games with trades finish.
   - The bots trade sometimes.
   - The server and UI round trip works.
6. **Docs:** the rules as implemented, the action layout, the measured effect (HeuristicBot with trades vs 3× without, on 1000+ games), and what is left for RL.
