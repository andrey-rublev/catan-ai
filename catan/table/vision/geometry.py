"""The island as points on a plane. One unit is the side of a tile."""
import numpy as np

from catan.engine.board import COAST, EDGE_VERTICES, TILE_XY, VERTEX_TILES, VERTEX_XY

STRETCH = np.array([3 ** .5 / 2, .5])
TILES = np.array(TILE_XY) * STRETCH
VERTICES = np.array(VERTEX_XY) * STRETCH
EDGES = VERTICES[np.array(EDGE_VERTICES)].mean(1)
EDGE_ANGLES = np.array([np.arctan2(*(VERTICES[v] - VERTICES[u])[::-1]) for u, v in EDGE_VERTICES])
# The middle of each possible harbour, off the coast.
_LAND = np.array([TILES[next(t for t in VERTEX_TILES[EDGE_VERTICES[e][0]] if t in VERTEX_TILES[EDGE_VERTICES[e][1]])]
                  for e in COAST])
HARBORS = EDGES[list(COAST)] + (EDGES[list(COAST)] - _LAND) * .72
CORNER_TILES = (0, 2, 11, 18, 16, 7)  # Clockwise on screen, where y points down.
CORNERS = TILES[list(CORNER_TILES)]

SIZE = 704  # Pixels of the straightened board.
SPAN = 12.4  # Units it shows.
SCALE = SIZE / SPAN


def to_flat(points: np.ndarray) -> np.ndarray:
    """Board units to pixels of the straightened board."""
    return np.asarray(points) * SCALE + SIZE / 2


FLAT = np.array([[SCALE, 0, SIZE / 2], [0, SCALE, SIZE / 2], [0, 0, 1.]])


def project(h: np.ndarray, points: np.ndarray) -> np.ndarray:
    p = np.c_[np.asarray(points, float), np.ones(len(points))] @ h.T
    return p[:, :2] / p[:, 2:]


def rotation(k: int) -> np.ndarray:
    """A turn of the board by ``k`` sixths."""
    a = k * np.pi / 3
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.]])


def turned(points: np.ndarray, k: int) -> np.ndarray:
    """Where each point lands after a turn: ``points[turned(points, k)[i]]`` is where point i went."""
    moved = project(rotation(k), points)
    return np.linalg.norm(moved[:, None] - points[None], axis=2).argmin(1)
