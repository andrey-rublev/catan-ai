# Task: bots

Read `AGENTS.md` and `docs/engine.md` first. You own `catan/bots/`, `tests/bots/`, `docs/bots.md`.
Do not modify `catan/engine/`; if you find an engine bug, describe it in `docs/bots.md` under "Engine issues".

Build baseline opponents and an evaluation harness. The RL agent will be measured against these.

1. `Bot` protocol: `act(game, legal_actions) -> int`, plus `name`. Bots only use information the engine's
   public view allows (no peeking at hidden hands or the dev deck).
2. `RandomBot` (uniform over legal actions, seeded).
3. `HeuristicBot`: a strong hand-written strategy. Settlement placement scoring by pip count, resource
   diversity, ports and scarcity; building priority (city > settlement > dev card > road toward a
   good spot); sensible robber placement (hit the leader, avoid own tiles); discard keeping what it needs;
   maritime trades toward the next build; play knights when the robber blocks it or for largest army.
   Expose tunable weights in a dataclass so they can be tuned later.
4. `catan/bots/arena.py`: `play_match(bots, n_games, seed, workers)` using multiprocessing; returns win
   rates with 95% confidence intervals, mean VP, mean game length, and seat-position balance (rotate seats).
   CLI: `python -m catan.bots.arena --bots heuristic,random,random,random --games 2000 --workers 8`.
5. Tests, including: HeuristicBot beats 3 RandomBots in ≥ 90% of 200 games; arena is deterministic
   for a fixed seed.

Report measured win rates in `docs/bots.md`.
