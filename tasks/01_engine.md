# Task: engine

Read `AGENTS.md` first. You own `catan/engine/`, `catan/__init__.py`, `tests/engine/`, `pyproject.toml`, `docs/engine.md`.

Build a complete, fast, deterministic rules engine for the standard base game of Catan-style play (2–4 players,
19 hex tiles, standard resource/number distribution, 9 harbors, robber, development cards, longest road,
largest army, first to 10 VP wins).

## Requirements
1. **Board** (`board.py`): hex topology with stable integer ids for tiles (19), vertices (54) and edges (72),
   plus adjacency tables (tile↔vertex, vertex↔edge, vertex↔vertex, edge↔edge). Random board generation from a
   seed (shuffled tiles, numbers, harbors) with an option for the fixed "beginner" layout. Optionally enforce
   that 6s and 8s are not adjacent.
2. **State** (`state.py`): everything needed to continue a game: board, per-player resources, dev cards
   (hand, bought-this-turn, played knights), buildings, roads, bank, dev deck, robber, phase, current player,
   dice roll, longest road / largest army holders, pending discards, turn number, RNG. Provide a cheap `clone()`.
3. **Actions** (`actions.py`): a fixed, enumerable action space with a stable integer index for every action
   (`ACTION_SPACE_SIZE`, `encode(action)->int`, `decode(int)->action`). Include: roll, end turn, build
   settlement/city/road at each location, buy dev card, play knight/road building/year of plenty/monopoly
   with their choices, move robber + steal target, discard (one resource at a time is fine), maritime trade
   4:1/3:1/2:1 by resource pair. Player-to-player trading may be omitted for v1 (document it).
4. **Game** (`game.py`): `Game.new(num_players, seed, ...)`, `legal_actions()` returning int indices,
   `legal_mask()` (numpy bool array of length ACTION_SPACE_SIZE), `step(action_int)`, `winner`, `is_over`,
   `current_player`, and setup phase (snake-order initial placement, second settlement grants resources).
   Handle 7s (discard >7 cards, move robber, steal), longest road with proper breaking by opponents'
   settlements, largest army, hidden VP cards, turn cap (e.g. 500 turns → draw).
5. **Observation helpers**: `state.public_view(player)` that hides other players' hand contents
   (counts only) and the dev deck order. The RL agent must only see legal information.
6. **Performance**: a script `python -m catan.engine.bench` plays random-vs-random games and prints games/sec.
   Target ≥ 300 full random games/sec on one core (report what you achieve).
7. **Tests**: thorough pytest coverage of setup, distance rule, resource distribution, robber/discards,
   each dev card, longest road (including breaks and ties), largest army, maritime trades, win detection,
   and a fuzz test that runs 2,000 random games with invariants (bank + hands conserve resources, VP math,
   no illegal states, every game terminates).
8. A tiny text renderer `catan.engine.render.ascii(state)` for debugging.

Done = all tests pass, bench runs, `docs/engine.md` documents the public API precisely (other agents will
build against it without reading your code).
