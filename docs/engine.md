# Engine

Python 3.11+ with NumPy for masks. From the repository root in PowerShell, use the project environment.

```powershell
.venv\Scripts\python.exe -m pip install -e ".[test]"
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m catan.engine.bench
.venv\Scripts\python.exe -m catan.engine.bench --individual-steps
```

## Play and replay

```python
from random import Random
from catan.engine import Game, Action, ActionType, encode, decode
from catan.engine.render import ascii

game = Game.new(4, seed=42)
policy = Random(1)
while not game.is_over:
    view = game.state.public_view(game.current_player)
    moves = game.legal_actions()
    i = policy.choice(moves)
    assert encode(decode(i)) == i
    game.step(i)
print(game.winner, ascii(game.state))
```

All API names below are exported by `catan.engine` except the renderer. All seat and location IDs are zero-based. Replaying the same integer actions with the same seed, options, engine and Python version reproduces the game. Keep policy randomness separate.

- `Game.new(num_players=4, seed=None, *, beginner=False, separate_red=True, max_turns=500)` accepts 2–4 seats and a positive turn limit. An integer seed controls board, deck, dice and steals. Omitting it requests fresh randomness. Two seats use the same rules and supplies as four.
- `game.current_player` is the seat that must act, including during discards. `game.winner` is a seat ID or `None`. Use `game.is_over` to distinguish a draw from ongoing play. A draw occurs when the last allowed turn ends without a win.
- `game.legal_actions() -> list[int]` returns a fresh list. `game.legal_mask()` returns a fresh NumPy bool array of shape `(330,)` with exactly those IDs true. Terminal games have no legal actions. Only send the list or mask to the acting seat.
- `game.step(action_int) -> None` checks legality before mutating. Illegal IDs raise `ValueError`. Inspect the new phase after every action. A single turn can involve many decisions.
- `game.state` is authoritative and private. Treat it as read-only. `game.state.clone()` copies mutable arrays and RNG state and shares the immutable board. `Game(state)` resumes in place and rebuilds derived indices. `game.clone()` returns an independent game.
- `game.random_playout(policy: random.Random) -> int` plays from the current position to completion in place, returning the decision count. It uses the same legal generator and transitions, skipping external input validation and list copies. Forced moves consume no policy RNG.
- `catan.engine.render.ascii(state_or_view) -> str` prints public information. Each tile shows ID, wood/brick/sheep/grain/ore/desert as W/B/S/G/O/D, number, and an asterisk on the robber. S and C before vertex IDs mark buildings.

## Action vocabulary

`ACTION_SPACE_SIZE = 330`. `Action(kind: ActionType, a: int = -1, b: int = -1)` is a named tuple. `encode(action) -> int` and `decode(i) -> Action` convert structural choices independently of legality. For example, `encode(Action(ActionType.BUILD_ROAD, 7))` is 12. Use action IDs for policy logits. Enum values identify kinds only.

| IDs inclusive | ActionType | a | b |
|---|---|---|---|
| 0 | ROLL | — | — |
| 1 | END_TURN | — | — |
| 2 | BUY_DEV | — | — |
| 3 | PLAY_KNIGHT | — | — |
| 4 | PLAY_ROAD_BUILDING | — | — |
| 5–76 | BUILD_ROAD | edge | — |
| 77–130 | BUILD_SETTLEMENT | vertex | — |
| 131–184 | BUILD_CITY | vertex | — |
| 185–189 | DISCARD | one resource | — |
| 190–194 | PLAY_MONOPOLY | resource | — |
| 195–209 | PLAY_YEAR_OF_PLENTY | resource | resource ≥ a |
| 210–229 | TRADE | give resource | distinct receive resource |
| 230–324 | MOVE_ROBBER | tile | absolute victim seat or -1 |
| 325–329 | PLAY_YEAR_OF_PLENTY | resource when bank has only one card | — |

Unused arguments are -1. Within a range pairs are lexicographic. Victim IDs always use the original seating even if a model rotates features. A tile with eligible opponents requires selecting one. Theft samples uniformly over that seat's individual resource cards. A trade automatically pays the best available ratio for one requested card. Player-to-player trading is omitted in v1.

## Board and card IDs

`Board.generate(seed=None, *, beginner=False, separate_red=True)` generates the same board as `Game.new` with matching options. The beginner option fixes terrain, tokens and harbors. Starting pieces are still chosen in snake order. Random boards shuffle all three, with adjacent 6/8 tokens forbidden by default.

- `Resource` IDs in vector order are WOOD 0, BRICK 1, SHEEP 2, WHEAT 3, ORE 4. `DevCard` IDs are KNIGHT 0, ROAD_BUILDING 1, YEAR_OF_PLENTY 2, MONOPOLY 3, VICTORY_POINT 4. Initial deck counts are (14, 2, 2, 2, 5). Each resource starts with 19 in the bank.
- `board.resources[19]` holds resource IDs or `DESERT = -1`. `numbers[19]` holds production totals with 0 for desert. `roll_tiles[0..12]` lists potential producing tiles before robber blocking.
- `harbor_edges[9]` aligns with `harbors[9]`. `vertex_harbor[54]` gives -1 for none, `GENERIC = 5` for 3:1 or a resource ID for 2:1. Both endpoints qualify.
- Coordinates are `tile_xy[19]` and `vertex_xy[54]`, ordered top to bottom then left to right. Render (x, y) as (√3 x, y) with y increasing downwards. Edges are sorted endpoint pairs.
- Immutable tuple tables indexed by source ID are `tile_vertices` (clockwise from top), `tile_neighbors`, `vertex_tiles`, `vertex_edges`, `vertex_neighbors`, `edge_vertices` and `edge_neighbors`. The vertex edge and neighbor lists align.

## Observation contract

`state.public_view(player) -> PublicView` returns a frozen snapshot. Sequences are tuples. Feed this view and the acting seat's mask to policies. No RNG, seed, deck order, opponents' card types or hidden scores are included. Bank stock and hand sizes are public, so deductions are possible, particularly with two seats.

Fields common to State and PublicView follow. Brackets denote lengths and n is `num_players`. State uses mutable lists for game arrays.

| Fields | Meaning |
|---|---|
| board, num_players, phase, winner | Board, n, Phase enum, winning seat or None |
| current_player, turn_player | acting seat and turn owner |
| turn, max_turns, dice_roll | setup turn 0, normal turns from 1, cap, total or 0 before rolling |
| setup_index, setup_vertex | completed setup pairs (0…2n), pending road anchor or -1 |
| robber, free_roads, pending_discards[n] | blocked tile, free placements left, cards still owed |
| owners[54], buildings[54], roads[72] | vertex owner or -1, level 0/1/2, edge owner or -1 |
| bank[5], trade_rates[n][5] | stock by resource and per-seat cost by resource given |
| dev_played, knights[n], road_lengths[n] | action card used this turn, knights played, longest trail per seat |
| longest_road, largest_army | holder seat or None |

View-specific fields are `player`, own `resources[5]`, own `dev_cards[5]` including new cards, own `bought_this_turn[5]` (zero off turn), `resource_counts[n]`, `dev_counts[n]`, `deck_size`, `visible_vp[n]` excluding hidden points, and `my_vp` including them. Counts include the viewer.

State instead has `resources[n][5]`, `dev_cards[n][5]`, the turn owner's `bought_this_turn[5]`, `dev_deck` (next draw at end), `rng`, and methods `visible_vp(p)` and `victory_points(p)`. `longest_road_length(state, player)` independently recomputes a seat's longest edge trail.

## Phases and scoring

`Phase` values in order from 0 through 7 are SETUP_SETTLEMENT, SETUP_ROAD, PRE_ROLL, DISCARD, ROBBER, MAIN, FREE_ROAD and OVER.

Setup alternates settlement and incident road for seats 0 through n−1 then n−1 through 0. Each second settlement collects one resource per adjacent productive tile. Normal turns begin with seat 0. PRE_ROLL allows a roll or an eligible development card. A seven makes each seat holding more than seven discard half rounded down, processed in ascending seat order. ROBBER follows even when no one discards. Production shortages pay nobody for that type if multiple seats claim it. A sole claimant takes up to available stock.

MAIN allows interleaved trade and construction. One previously held action card may be used per turn. Knights enter ROBBER. Road Building enters FREE_ROAD for up to two consecutive legal BUILD_ROAD actions. Both resume the prior phase. Cities replace settlements. Piece limits are 15 roads, 5 settlements and 4 cities per seat.

Settlements, cities and hidden VP cards score 1, 2 and 1 respectively. Each award adds 2. Minimums are five connected roads or three knights. Opposing buildings stop traversal. Edges cannot repeat. An incumbent keeps a top tie, otherwise a tied award is vacant. Only the turn owner wins at ten or more, including newly bought points. An off-turn road award can win at the start of the recipient's turn.

## Verification

The full suite includes 2,000 seeded random games across 2–4 seats. It checks resource conservation at every action, scores after scoring actions, periodic independent road and build checks, legal continuation after cloning, and termination. Separate replay tests compare random rollouts with individual steps.

On one pinned logical CPU (Intel Core Ultra 7 258V, Windows, CPython 3.13.5), 1,000 four-seat games with seed 0 and the default 500-turn cap measured **303.5 games/sec** for random playouts and **263.7 games/sec** with `--individual-steps`. Both runs produced 325,892 turns, 1,038,815 decisions and 126 draws. Timing includes board generation and setup. The benchmark accepts `--games`, `--players` and `--seed`. It samples legal actions uniformly. Throughput depends on core selection and load.

The Windows sandbox denied access to the base Python referenced by the repository venv. Verification used a temporary copy of that launcher pointing to the matching signed Python 3.13.5 runtime with the repository venv's NumPy 2.5.5 and pytest 9.2.0. The final suite disabled pytest's cache because the sandbox also denied cache writes.
