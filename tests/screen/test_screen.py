"""The screen reader against boards drawn here with plain shapes, in the measured proportions."""
from random import Random

import numpy as np
import pytest

from catan.engine import Board
from catan.engine.board import EDGE_VERTICES, TILE_XY, VERTEX_XY
from catan.table.screen import DROP, LAND, PAINT, PIER, RESOURCE, SIGN, SQRT3, TOKEN, blobs, read, standard

SEA = (9, 103, 166)
FONT = {c: np.array([[int(x) for x in row] for row in rows.split()]) for c, rows in {
    "1": "110 110 010 010 010 111 111", "2": "111 111 001 111 100 111 111", "3": "111 111 001 111 001 111 111",
    "4": "101 101 101 111 111 001 001", "5": "111 111 100 111 001 111 111", "6": "111 111 100 111 101 111 111",
    "8": "111 101 101 111 101 111 111", "9": "111 101 101 111 001 111 111", "0": "111 101 101 101 101 101 111"}.items()}


def draw(board, side, middle, towns={}, roads={}, robber=None, size=(900, 1200), cities=(), dice=None):
    image = np.empty((*size, 3), np.uint8)
    image[:] = SEA
    yy, xx = np.mgrid[:size[0], :size[1]]

    def near(x, y, r=1.1):
        return np.s_[max(0, int(y - r * side)):int(y + r * side) + 2, max(0, int(x - r * side)):int(x + r * side) + 2]

    def at(x, y):
        return middle[0] + x * side * SQRT3 / 2, middle[1] + y * side / 2

    def box(x, y, rx, ry, color):
        a = near(x, y)
        image[a][(abs(xx[a] - x) <= rx) & (abs(yy[a] - y) <= ry)] = color

    names = {v: k for k, v in RESOURCE.items()}
    for (x, y), resource, number in zip(TILE_XY, board.resources, board.numbers):
        cx, cy = at(x, y)
        a = near(cx, cy)
        u, v = abs(xx[a] - cx) / side, abs(yy[a] - cy) / side
        for grow, color in ((1, (225, 180, 105)), (.93, LAND[names[resource]])):
            image[a][(u <= SQRT3 / 2 * grow) & (v <= grow - u / SQRT3)] = color
        if number:
            w = TOKEN * SQRT3 * side
            left, top = round(cx - w / 2), round(cy + DROP * side - w / 2)
            image[top:top + round(w), left:left + round(w)] = (234, 233, 229)
            ink = (200, 0, 0) if number in (6, 8) else (0, 70, 10)
            dot, start = w * .55 / 7, left + w / 2 - w * .23 * len(str(number)) + w * .02
            for i, c in enumerate(str(number)):
                for r, row in enumerate(FONT[c]):
                    for k, on in enumerate(row):
                        if on:
                            x0, y0 = start + i * w * .46 + k * w * .14, top + w * .12 + r * dot
                            image[round(y0):round(y0 + dot), round(x0):round(x0 + w * .14)] = ink
            pips = 6 - abs(7 - number)
            for i in range(pips):
                x0 = left + w / 2 + (i - (pips - 1) / 2) * w * .14
                image[round(top + w * .76):round(top + w * .84), round(x0 - w * .035):round(x0 + w * .035)] = ink
    goods = [*list(SIGN)[:4], "ore", "any"]
    for e, kind in zip(board.harbor_edges, board.harbors):
        ends = [np.array(at(*VERTEX_XY[v])) for v in EDGE_VERTICES[e]]
        land = next(np.array(at(*TILE_XY[t])) for t in board.vertex_tiles[EDGE_VERTICES[e][0]]
                    if t in board.vertex_tiles[EDGE_VERTICES[e][1]])
        mid = sum(ends) / 2
        sign = mid + (mid - land) / np.linalg.norm(mid - land) * .9 * side - [0, .18 * side]
        for end in ends:
            for k in np.linspace(.2, .6, 25):
                box(*(end + k * (sign - end)), .07 * side, .07 * side, PIER)
        box(*(sign - [0, .2 * side]), .27 * side, .2 * side, SIGN[goods[kind]])
        box(*(sign + [0, .13 * side]), .27 * side, .11 * side, (241, 240, 239))
    if dice:
        for i, n in enumerate(dice):
            x, y, w = size[1] - (2.2 - i * .86) * side, size[0] - .6 * side, .39 * side
            box(x, y, w, w, (185, 200, 205))
            spots = {1: [4], 2: [2, 6], 3: [2, 4, 6], 4: [0, 2, 6, 8], 5: [0, 2, 4, 6, 8], 6: [0, 2, 3, 5, 6, 8]}[n]
            for k in spots:
                box(x + (k % 3 - 1) * .55 * w, y + (k // 3 - 1) * .55 * w, .22 * w, .22 * w, (40, 40, 40))
    for e, color in roads.items():
        (ax, ay), (bx, by) = (at(*VERTEX_XY[v]) for v in EDGE_VERTICES[e])
        a = near((ax + bx) / 2, (ay + by) / 2)
        x, y = xx[a] - ax, yy[a] - ay
        t = np.clip((x * (bx - ax) + y * (by - ay)) / side ** 2, .15, .85)
        image[a][np.hypot(x - t * (bx - ax), y - t * (by - ay)) < .09 * side] = PAINT[color]
    for v, color in towns.items():
        x, y = at(*VERTEX_XY[v])
        box(x, y - .06 * side, .25 * side, .25 * side, PAINT[color])
        if v in cities:
            box(x + .3 * side, y + .04 * side, .08 * side, .14 * side, PAINT[color])
    if robber is not None:
        x, y = at(*TILE_XY[robber])
        box(x - .48 * side, y - .2 * side, .17 * side, .34 * side, (90, 60, 120))
    return image


def scene(seed):
    rng = Random(seed)
    colors = rng.sample(["red", "blue", "green", "black", "orange"], 4)
    towns = {v: rng.choice(colors) for v in rng.sample(range(54), 9)}
    roads = {e: rng.choice(colors) for e in rng.sample(range(72), 14)}
    return Board.generate(seed), towns, roads, rng.randrange(19), set(rng.sample(sorted(towns), 3)), (rng.randint(1, 6), rng.randint(1, 6))


@pytest.mark.parametrize("seed, side", [(s, side) for s, side in enumerate((48.1, 55, 62.7, 70, 77.3, 83, 51.9, 66.6))])
def test_a_drawn_board_is_read(seed, side):
    board, towns, roads, robber, cities, dice = scene(seed)
    got = standard(read(draw(board, side, (590.4, 520.7), towns, roads, robber, (1100, 1300), cities, dice)))
    assert got == dict(resources=list(board.resources), numbers=list(board.numbers), robber=robber, towns=towns, roads=roads,
                       cities=cities, dice=dice, harbors=dict(zip(board.harbor_edges, [h if h >= 0 else 5 for h in board.harbors])))


def test_an_empty_board_has_no_pieces():
    board = Board.generate(5)
    got = standard(read(draw(board, 60, (600, 450))))
    assert not got["towns"] and not got["roads"] and got["dice"] is None and got["robber"] is None


def test_pictures_without_a_whole_board():
    rng = np.random.default_rng(0)
    assert read(np.zeros((400, 600, 3), np.uint8)) is None
    assert read(np.full((400, 600, 3), 255, np.uint8)) is None
    read(rng.integers(0, 256, (300, 400, 3), dtype=np.uint8))
    half = read(draw(Board.generate(1), 60, (600, 450))[:, :600])
    assert half is None or standard(half) is None


def test_blobs():
    mask = np.array([[1, 0, 1, 0], [1, 1, 1, 0], [0, 0, 0, 1]], bool)
    assert sorted(blobs(mask)) == [(0, 0, 2, 1, 5), (3, 2, 3, 2, 1)]
