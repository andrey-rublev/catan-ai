"""Pointy-top hexes on an integer lattice. All connectivity is shared."""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from math import atan2
from random import Random
from typing import ClassVar, NamedTuple


class Resource(IntEnum):
    WOOD = 0
    BRICK = 1
    SHEEP = 2
    WHEAT = 3
    ORE = 4


DESERT = -1
GENERIC = 5
TILE_XY = tuple((x, y * 3) for y in range(-2, 3)
                for x in range(abs(y) - 4, 5 - abs(y), 2))
_CORNERS = ((0, -2), (1, -1), (1, 1), (0, 2), (-1, 1), (-1, -1))
Table = tuple[tuple[int, ...], ...]


class Connections(NamedTuple):
    tile_xy: Table
    vertex_xy: Table
    tile_vertices: Table
    tile_neighbors: Table
    vertex_tiles: Table
    vertex_edges: Table
    vertex_neighbors: Table
    edge_vertices: Table
    edge_neighbors: Table


def connect(tile_xy: Table) -> Connections:
    """Number the corners and edges of any set of hexes, and what touches what."""
    vertex_xy = tuple(sorted({(x + dx, y + dy) for x, y in tile_xy
                              for dx, dy in _CORNERS}, key=lambda pt: pt[::-1]))
    sites = range(len(vertex_xy))
    tile_vertices = tuple(tuple(vertex_xy.index((x + dx, y + dy)) for dx, dy in _CORNERS)
                          for x, y in tile_xy)
    vertex_tiles = tuple(tuple(t for t, vs in enumerate(tile_vertices) if v in vs) for v in sites)
    edge_vertices = tuple(sorted({(min(u, v), max(u, v)) for vs in tile_vertices
                                  for u, v in zip(vs, vs[1:] + vs[:1])}))
    vertex_edges = tuple(tuple(e for e, uv in enumerate(edge_vertices) if v in uv) for v in sites)
    vertex_neighbors = tuple(tuple(sum(edge_vertices[e]) - v for e in edges)
                             for v, edges in enumerate(vertex_edges))
    edge_neighbors = tuple(tuple(i for v in uv for i in vertex_edges[v] if i != e)
                           for e, uv in enumerate(edge_vertices))
    tile_neighbors = tuple(tuple(sorted({n for v in vs for n in vertex_tiles[v] if n != t}))
                           for t, vs in enumerate(tile_vertices))
    return Connections(tile_xy, vertex_xy, tile_vertices, tile_neighbors, vertex_tiles, vertex_edges,
                       vertex_neighbors, edge_vertices, edge_neighbors)


STANDARD = connect(TILE_XY)
(_, VERTEX_XY, TILE_VERTICES, TILE_NEIGHBORS, VERTEX_TILES, VERTEX_EDGES, VERTEX_NEIGHBORS,
 EDGE_VERTICES, EDGE_NEIGHBORS) = STANDARD


def coast_angle(links: Connections, edge: int) -> float:
    (x, y), (a, b) = (links.vertex_xy[v] for v in links.edge_vertices[edge])
    return atan2(x + a, -y - b)


# Rotate the coastal walk to start at the top-left hex's upper-left edge.
_rim = sorted((e for e, (u, v) in enumerate(EDGE_VERTICES)
               if len(set(VERTEX_TILES[u]) & set(VERTEX_TILES[v])) == 1),
              key=lambda e: coast_angle(STANDARD, e))
_start = _rim.index(EDGE_VERTICES.index(tuple(sorted(TILE_VERTICES[0][i] for i in (0, 5)))))
COAST = tuple(_rim[_start:] + _rim[:_start])
HARBOR_EDGES = tuple(COAST[i] for i in (0, 3, 7, 10, 13, 17, 20, 23, 27))

_TERRAIN = (4, 2, 0,  3, 1, 2, 1,  3, 0, DESERT, 0, 4,  0, 4, 3, 2,  1, 3, 2)
_NUMBERS = (10, 2, 9,  12, 6, 4, 10,  9, 11, 0, 3, 8,  8, 3, 4, 5,  5, 6, 11)
_PORTS = (GENERIC, 3, 4, GENERIC, 2, GENERIC, GENERIC, 1, 0)


@dataclass(frozen=True, slots=True)
class Board:
    resources: tuple[int, ...]
    numbers: tuple[int, ...]
    harbors: tuple[int, ...]
    vertex_harbor: tuple[int, ...]
    roll_tiles: Table

    tile_xy: ClassVar[Table] = TILE_XY
    vertex_xy: ClassVar[Table] = VERTEX_XY
    tile_vertices: ClassVar[Table] = TILE_VERTICES
    tile_neighbors: ClassVar[Table] = TILE_NEIGHBORS
    vertex_tiles: ClassVar[Table] = VERTEX_TILES
    vertex_edges: ClassVar[Table] = VERTEX_EDGES
    vertex_neighbors: ClassVar[Table] = VERTEX_NEIGHBORS
    edge_vertices: ClassVar[Table] = EDGE_VERTICES
    edge_neighbors: ClassVar[Table] = EDGE_NEIGHBORS
    harbor_edges: ClassVar[tuple[int, ...]] = HARBOR_EDGES
    # Only islands of another shape have a name or hidden tiles. See maps.py.
    name: ClassVar[str] = ""
    fog: ClassVar[tuple[int, ...]] = ()

    def first_robber(self) -> int:
        return self.resources.index(DESERT)

    @classmethod
    def generate(cls, seed: int | None = None, *, beginner: bool = False,
                 separate_red: bool = True) -> Board:
        return cls._generate(Random(seed), beginner, separate_red)

    @classmethod
    def _generate(cls, rng: Random, beginner: bool, separate_red: bool) -> Board:
        terrain, numbers, ports = list(_TERRAIN), list(_NUMBERS), list(_PORTS)
        if not beginner:
            rng.shuffle(terrain)
            rng.shuffle(ports)
            desert = terrain.index(DESERT)
            numbers.remove(0)
            while True:
                rng.shuffle(numbers)
                numbers.insert(desert, 0)
                if not separate_red or all(
                    numbers[n] not in (6, 8) for t, k in enumerate(numbers)
                    if k in (6, 8) for n in TILE_NEIGHBORS[t] if n < t
                ):
                    break
                numbers.pop(desert)
        harbors = [-1] * 54
        for edge, port in zip(HARBOR_EDGES, ports):
            u, v = EDGE_VERTICES[edge]
            harbors[u] = harbors[v] = port
        rolls: list[list[int]] = [[] for _ in range(13)]
        for tile, number in enumerate(numbers):
            if number:
                rolls[number].append(tile)
        return cls(tuple(terrain), tuple(numbers), tuple(ports), tuple(harbors),
                   tuple(map(tuple, rolls)))
