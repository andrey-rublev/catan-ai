# Islands of other shapes

`catan/engine/maps.py`, chosen under **Island** on the start screen. The standard island is unchanged: the same seeds give the same games, every action keeps its
number, and it plays as fast as before.

| Island | Tiles | What is different |
| --- | ---: | --- |
| Woodland | 55, of them 30 hidden | A ring of forest around a lake with six 2:1 wood harbors. Everything else has to be found |
| Frontier | 37, of them 18 hidden | The usual 19 tiles in the middle, hidden land all around, harbors on the far shore |
| Lagoon | 30 | A ring around a lake, harbors on both shores, nothing hidden |

## Hidden tiles

- They are drawn as clouds. The first road that reaches a corner of one uncovers it, and whoever built the road takes one card of it if the bank has one.
- The robber can't go there. First settlements stand on known land. If no such corner is left, one next to a cloud is allowed, and it uncovers the tile without a card.
- Nobody is told what is hidden, not even that a bot could look: in the public board a hidden tile is a desert listed in `Board.fog`. The real land is in
  `State.hidden`, drawn from the room's secret number and not from the island's seed, which players see.
- A road that found land can't be taken back.

## Who plays

Medium, Easy and the five styles. Hard and Expert take the standard board as fixed inputs, so Medium plays in their place, as with two or three players. The coach
gives Medium's advice, and these games don't count for the profile's rating.

Medium values a corner by its known tiles. Each hidden tile now adds 12 (`UNKNOWN` in `catan/bots/heuristic.py`). One seat with that value against three that see
nothing in clouds, 1,000 to 1,200 games each, where an equal player wins 25%:

| Worth of a hidden tile | 3 | 6 | 12 | 20 | 30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Woodland | 34.9% | 42.8% | 45.6% | 46.0% | 46.8% |
| Frontier | 30.0% | 35.0% | 36.2% | 36.3% | |

## Another island

Add a function to `ISLANDS`. It names the rings that are sea, the known land, the numbers, the harbors and what lies hidden. Everything else follows, up to 64 tiles,
160 corners and 240 edges. Connections come from `connect` in `board.py`.

## Left undone

- A Hard AI for these islands. It needs networks that read any map, for example the board network of `tools/board_values.py`, and training games on many islands.
- An editor for the player's own maps.
