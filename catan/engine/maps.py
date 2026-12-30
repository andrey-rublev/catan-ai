"""Islands of other shapes: more land, inner lakes, harbors on them, and hidden tiles.

A hidden tile lies in the board as a desert that is listed in ``Board.fog``. What it really holds is in ``State.hidden``,
which no public view shows. The first road (or settlement) that reaches one of its corners turns it over, and the player
who built the road takes one card of it. See docs/custom_maps.md.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import lru_cache
from random import Random
from typing import NamedTuple

from .board import DESERT, GENERIC, Board, Connections, Table, coast_angle, connect

Hidden = dict[int, tuple[int, int]]


@dataclass(frozen=True)
class MapBoard(Board):
    """A board that brings its own connections. ``pool`` is what the hidden tiles are drawn from, in any order."""
    tile_xy: Table = field(default=(), repr=False)
    vertex_xy: Table = field(default=(), repr=False)
    tile_vertices: Table = field(default=(), repr=False)
    tile_neighbors: Table = field(default=(), repr=False)
    vertex_tiles: Table = field(default=(), repr=False)
    vertex_edges: Table = field(default=(), repr=False)
    vertex_neighbors: Table = field(default=(), repr=False)
    edge_vertices: Table = field(default=(), repr=False)
    edge_neighbors: Table = field(default=(), repr=False)
    harbor_edges: tuple[int, ...] = ()
    name: str = ""
    fog: tuple[int, ...] = ()
    pool: tuple[tuple[int, ...], tuple[int, ...]] = field(default=((), ()), repr=False)

    def first_robber(self) -> int:
        return next(t for t, r in enumerate(self.resources) if r == DESERT and t not in self.fog)

    def hide(self, rng: Random) -> Hidden:
        terrain, numbers = map(list, self.pool)
        rng.shuffle(terrain)
        rng.shuffle(numbers)
        return {t: (r, numbers.pop() if r != DESERT else 0) for t, r in zip(self.fog, terrain, strict=True)}

    def sites(self, free: set[int]) -> set[int]:
        """Where a first settlement may stand: on land that is known and produces, if any such corner is left."""
        land = {v for v in free if any(self.numbers[t] for t in self.vertex_tiles[v])}
        return {v for v in land if not any(t in self.fog for t in self.vertex_tiles[v])} or land or free

    def reveal(self, found: Hidden) -> MapBoard:
        resources, numbers = list(self.resources), list(self.numbers)
        for t, (resource, number) in found.items():
            resources[t], numbers[t] = resource, number
        return replace(self, resources=tuple(resources), numbers=tuple(numbers), roll_tiles=_rolls(numbers),
                       fog=tuple(t for t in self.fog if t not in found))


class Island(NamedTuple):
    title: str
    about: str
    make: Callable[[Random, bool], MapBoard]


def _rolls(numbers: list[int]) -> Table:
    return tuple(tuple(t for t, n in enumerate(numbers) if n == roll) if roll else () for roll in range(13))


def ring(xy: tuple[int, ...]) -> int:
    """How many hexes away from the middle."""
    row = abs(xy[1]) // 3
    return max(row, (abs(xy[0]) + row) // 2)


@lru_cache(None)
def _shape(largest: int, sea: frozenset[int]) -> tuple[Connections, tuple[int, ...], tuple[int, ...]]:
    """All hexes up to ring ``largest`` without the rings in ``sea``. Then the edges of the outer coast, and of the lake."""
    tiles = tuple((x, 3 * y) for y in range(-largest, largest + 1)
                  for x in range(abs(y) - 2 * largest, 2 * largest + 1 - abs(y), 2) if ring((x, 3 * y)) not in sea)
    links = connect(tiles)
    outer, lake = [], []
    for e, (u, v) in enumerate(links.edge_vertices):
        shared = set(links.vertex_tiles[u]) & set(links.vertex_tiles[v])
        if len(shared) == 1:
            (x, y), (a, b), (c, d) = links.tile_xy[shared.pop()], links.vertex_xy[u], links.vertex_xy[v]
            beyond = ring((a + c - x, b + d - y))
            if beyond > largest:
                outer.append(e)
            elif ring((x, y)) > beyond:
                lake.append(e)
    key = lambda e: coast_angle(links, e)
    return links, tuple(sorted(outer, key=key)), tuple(sorted(lake, key=key))


def _apart(links: Connections, numbers: list[int]) -> bool:
    return all(numbers[n] not in (6, 8) for t, k in enumerate(numbers) if k in (6, 8) for n in links.tile_neighbors[t])


def _build(name: str, links: Connections, land: dict[int, int], tokens: list[int], harbors: dict[int, int], rng: Random,
           separate_red: bool, pool: tuple[list[int], list[int]] = ([], [])) -> MapBoard:
    """``land`` gives the known tiles their terrain. The number ``tokens`` are shuffled over those that produce."""
    n = len(links.tile_xy)
    resources = tuple(land.get(t, DESERT) for t in range(n))
    while True:
        rng.shuffle(tokens)
        draw = iter(tokens)
        numbers = [next(draw) if r != DESERT else 0 for r in resources]
        if not separate_red or _apart(links, numbers):
            break
    corner = [-1] * len(links.vertex_xy)
    for e, port in harbors.items():
        for v in links.edge_vertices[e]:
            corner[v] = port
    return MapBoard(resources, tuple(numbers), tuple(harbors.values()), tuple(corner), _rolls(numbers), *links,
                    harbor_edges=tuple(harbors), name=name, fog=tuple(t for t in range(n) if t not in land),
                    pool=(tuple(pool[0]), tuple(pool[1])))


_STANDARD = [2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12]


def _spread(edges: tuple[int, ...], count: int) -> list[int]:
    return [edges[i * len(edges) // count] for i in range(count)]


def _facing(links: Connections, lake: tuple[int, ...]) -> list[int]:
    """The six lake edges that look straight at the middle."""
    size = lambda e: sum(sum(links.vertex_xy[v][i] for v in links.edge_vertices[e]) ** 2 * (3, 1)[i] for i in (0, 1))
    nearest = {e: size(e) for e in lake}
    return sorted((e for e in lake if nearest[e] == max(nearest.values())), key=lake.index)


def _woodland(rng: Random, separate_red: bool) -> MapBoard:
    links, _, lake = _shape(4, frozenset({1}))
    land = {}
    for t, (x, y) in enumerate(links.tile_xy):
        row, far = abs(y) // 3, ring((x, y))
        corner = (row, abs(x)) in ((0, 6), (3, 3))
        if far == 0:
            land[t] = DESERT
        elif far == 2 or far == 3 and not corner:
            land[t] = 0
    tokens = [2, 3, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 6, 6, 8, 8, 9, 9, 9, 9, 10, 10, 10, 11]
    pool = [1] * 7 + [2] * 8 + [3] * 8 + [4] * 6 + [DESERT], _STANDARD + [3, 4, 5, 5, 6, 8, 9, 9, 10, 10, 11]
    return _build("woodland", links, land, tokens, dict.fromkeys(_facing(links, lake), 0), rng, separate_red, pool)


def _lagoon(rng: Random, separate_red: bool) -> MapBoard:
    links, outer, lake = _shape(3, frozenset({0, 1}))
    terrain = [0] * 6 + [1] * 5 + [2] * 6 + [3] * 6 + [4] * 5 + [DESERT] * 2
    ports = [0, 1, 2, 3, 4] + [GENERIC] * 6
    rng.shuffle(terrain)
    rng.shuffle(ports)
    tokens = [2, 2, 12, 12] + 3 * [3, 4, 5, 6, 8, 9, 10, 11]
    edges = _facing(links, lake) + _spread(outer, 5)
    return _build("lagoon", links, dict(enumerate(terrain)), tokens, dict(zip(edges, ports)), rng, separate_red)


def _frontier(rng: Random, separate_red: bool) -> MapBoard:
    links, outer, _ = _shape(3, frozenset())
    terrain = [0] * 4 + [1] * 3 + [2] * 4 + [3] * 4 + [4] * 3 + [DESERT]
    ports = [0, 1, 2, 3, 4] + [GENERIC] * 4
    rng.shuffle(terrain)
    rng.shuffle(ports)
    known = [t for t, xy in enumerate(links.tile_xy) if ring(xy) < 3]
    pool = [0] * 3 + [1] * 4 + [2] * 3 + [3] * 3 + [4] * 4 + [DESERT], [2, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12]
    return _build("frontier", links, dict(zip(known, terrain)), _STANDARD.copy(), dict(zip(_spread(outer, 9), ports)), rng,
                  separate_red, pool)


ISLANDS = {
    "woodland": Island("Woodland", "A ring of forest around a lake. Every other resource is hidden under the clouds.", _woodland),
    "frontier": Island("Frontier", "The usual island in the middle, with hidden land all around it.", _frontier),
    "lagoon": Island("Lagoon", "A wide ring around a lake, with harbors on both shores. Nothing is hidden.", _lagoon),
}


def make_board(name: str | None, seed: int | None = None, *, separate_red: bool = True) -> Board:
    """The standard island without a name, otherwise one of ``ISLANDS``."""
    if name is None:
        return Board.generate(seed, separate_red=separate_red)
    return ISLANDS[name].make(Random(seed), separate_red)
