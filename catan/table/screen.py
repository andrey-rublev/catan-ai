"""Read a flat, drawn board from plain screen pixels. Needs numpy alone.

It measures: the white number tokens give the grid, their pips and digits the numbers, and colours everything else. No picture is
kept and nothing is learned from one.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from catan.engine.board import EDGE_VERTICES, TILE_XY, VERTEX_XY

TOKEN = .372  # Width of a number token, in distances between tiles.
DROP = .30  # A token lies this far below the middle of its tile, in tile sides.
SQRT3 = 3 ** .5
LAND = dict(wood=(20, 146, 60), brick=(225, 97, 38), sheep=(147, 182, 10), wheat=(240, 184, 27), desert=(200, 190, 145), ore=(160, 163, 160))
CLOUD = (198, 198, 198)  # Land that nobody has seen yet.
RESOURCE = dict(wood=0, brick=1, sheep=2, wheat=3, ore=4, desert=-1)
PAINT = dict(red=(225, 0, 0), blue=(20, 115, 240), green=(15, 235, 40), black=(100, 100, 102), orange=(245, 135, 20),
             white=(235, 235, 235), purple=(135, 60, 190))
SIGN = dict(wood=(20, 146, 60), brick=(225, 97, 38), sheep=(147, 182, 10), wheat=(240, 184, 27), ore=(160, 163, 160), any=(55, 100, 225))
ROADS = {**PAINT, "green": (42, 205, 65), "blue": (45, 112, 250)}  # Roads are paler along the middle.
PAIRS = {5: (6, 8), 4: (5, 9), 3: (4, 10), 2: (3, 11), 1: (2, 12)}
BACK = {**LAND, "path": (225, 180, 110), "sea": (9, 103, 166), "foam": (100, 190, 235), "cloud": CLOUD}
PIER = (160, 115, 80)
NEAR = 62.  # Colours further apart than this are different ones.

Cell = tuple[int, int]  # Like TILE_XY: tiles in a row are 2 apart, rows are 3 apart and shifted by 1.


@dataclass
class Screen:
    """What the picture shows. Corners and edges are named by their place on the grid, whatever the island's shape."""

    side: float  # Pixels.
    origin: tuple[float, float]  # The middle of tile (0, 0).
    land: dict[Cell, str] = field(default_factory=dict)
    numbers: dict[Cell, int] = field(default_factory=dict)
    towns: dict[Cell, str] = field(default_factory=dict)  # Corner to colour.
    roads: dict[Cell, str] = field(default_factory=dict)  # Twice the middle of an edge to colour.
    robber: Cell | None = None
    cities: set[Cell] = field(default_factory=set)  # Those of the towns that are cities.
    harbors: dict[Cell, str] = field(default_factory=dict)  # Twice the middle of a coast edge to a resource or "any".
    dice: tuple[int, int] | None = None

    def at(self, x: float, y: float) -> tuple[float, float]:
        return self.origin[0] + x * self.side * SQRT3 / 2, self.origin[1] + y * self.side / 2


def blobs(mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """Connected areas as left, top, right, bottom (inclusive) and size."""
    edge = np.diff(np.pad(mask, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    rows, starts = np.nonzero(edge == 1)
    ends = np.nonzero(edge == -1)[1]
    parent = list(range(len(rows)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = np.searchsorted(rows, np.arange(mask.shape[0] + 1))
    a, b = starts.tolist(), ends.tolist()
    for y in range(1, mask.shape[0]):
        i, j = int(first[y - 1]), int(first[y])
        end_i, end_j = j, int(first[y + 1])
        while i < end_i and j < end_j:
            if a[i] < b[j] and a[j] < b[i]:
                parent[root(j)] = root(i)
            if b[i] < b[j]:
                i += 1
            else:
                j += 1
    box: dict[int, list[int]] = {}
    for i, y in enumerate(rows.tolist()):
        o = box.setdefault(root(i), [a[i], y, b[i] - 1, y, 0])
        o[0], o[2], o[3], o[4] = min(o[0], a[i]), max(o[2], b[i] - 1), y, o[4] + b[i] - a[i]
    return [tuple(o) for o in box.values()]


def _grid(tokens: np.ndarray, width: float) -> tuple[float, np.ndarray, np.ndarray] | None:
    """The tile side, the middle of cell (0, 0) and the cell of each token (or a far one for strays)."""
    best = None
    for start in tokens:
        side, origin = width / TOKEN / SQRT3, start
        for _ in range(4):
            unit = np.array([side * SQRT3 / 2, side / 2])
            steps = (tokens - origin) / unit
            row = np.round(steps[:, 1] / 3).astype(int)
            col = (np.round((steps[:, 0] - row % 2) / 2) * 2 + row % 2).astype(int)
            cells = np.stack([col, 3 * row], 1)
            good = np.linalg.norm((steps - cells) * unit, axis=1) < .18 * side
            if good.sum() < 5:
                break
            # The best scale and shift for the tokens that fit.
            p, q = cells[good] * [SQRT3 / 2, .5], tokens[good]
            pc, qc = p.mean(0), q.mean(0)
            side = float(((p - pc) * (q - qc)).sum() / ((p - pc) ** 2).sum())
            origin = qc - side * pc
        else:
            if best is None or good.sum() > best[0]:
                best = int(good.sum()), side, origin, np.where(good[:, None], cells, 999)
        if best and best[0] > .9 * len(tokens):
            break
    return best and best[1:]


def _digits(token: np.ndarray) -> int | None:
    """The number on a token, from its pips and the shape of its figures."""
    h, w = token.shape[:2]
    shade = token.astype(int).min(2)
    low, high = np.percentile(shade, 3), np.percentile(shade, 90)
    if high - low < 60:
        return None
    ink = np.clip((high - shade) / (high - low), 0, 1)
    strip = ink[int(.73 * h):int(.87 * h) + 1, int(.08 * w):int(.92 * w)].max(0)  # A piece can cover the rim below.
    dots = np.flatnonzero(strip > .3)  # Small ones run together, so go by how wide the row is.
    pips = round((dots[-1] - dots[0] + 1 - .06 * w) / (.14 * w)) + 1 if len(dots) else 0
    if pips not in PAIRS:
        return None
    figure = ink[int(.06 * h):int(.74 * h), int(.09 * w):int(.91 * w)] > .5
    ys, xs = np.nonzero(figure)
    if len(ys) < 8:
        return None
    figure = figure[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    small, large = PAIRS[pips]
    if pips < 4:
        return large if figure.shape[1] > .95 * figure.shape[0] else small
    # 8 and 9 have ink on the right above the middle, where 6 and 5 are open.
    fh, fw = figure.shape
    top = round(.31 * fh)
    return large if figure[top:max(round(.42 * fh), top + 1), int(.68 * fw):].mean() > .5 else small


def _patch(image: np.ndarray, x: float, y: float, rx: float, ry: float) -> np.ndarray:
    h, w = image.shape[:2]
    x0, x1, y0, y1 = int(round(x - rx)), int(round(x + rx)) + 1, int(round(y - ry)), int(round(y + ry)) + 1
    return image[max(0, y0):min(h, y1), max(0, x0):min(w, x1)].reshape(-1, 3).astype(float)


def _named(pixels: np.ndarray, colors: dict[str, tuple]) -> tuple[str | None, float]:
    """The colour most pixels are close to, and the share of pixels that are."""
    if not len(pixels):
        return None, 0.
    far = np.linalg.norm(pixels[:, None] - np.array(list(colors.values()), float), axis=2)
    votes = Counter(np.where(far.min(1) < NEAR, far.argmin(1), -1).tolist())
    votes.pop(-1, None)
    if not votes:
        return None, 0.
    key, n = votes.most_common(1)[0]
    return list(colors)[key], n / len(pixels)


def read(image: np.ndarray) -> Screen | None:
    """The board in a picture (height x width x RGB), or None if there is none."""
    found = []
    for x0, y0, x1, y1, size in blobs(image.min(2) > 215):
        w, h = x1 - x0 + 1, y1 - y0 + 1
        if w >= 16 and abs(w - h) <= .12 * w + 1 and .45 < size / (w * h) < .93:
            found.append((x0, y0, w, h))
    if len(found) < 5:
        return None
    found = np.array(found, float)
    # Tokens are the most common size of square.
    same = np.abs(found[:, None, 2] - found[None, :, 2]) <= .08 * found[:, 2:3] + 1
    found = found[same[same.sum(1).argmax()]]
    if len(found) < 5:
        return None
    middles = found[:, :2] + found[:, 2:] / 2
    grid = _grid(middles, float(np.median(found[:, 2])))
    if grid is None:
        return None
    side, origin, cells = grid
    out = Screen(side, (float(origin[0]), float(origin[1] - DROP * side)))
    for (x, y, w, h), cell in zip(found.astype(int), cells.tolist()):
        if cell[0] == 999:
            continue
        number = _digits(image[y:y + h, x:x + w])
        if number:
            out.numbers[tuple(cell)] = number
        out.land[tuple(cell)] = "ore"
    for cell in list(out.land):
        out.land[cell] = _terrain(image, out, cell, token=True) or "ore"
    # A desert has no token, so look on every free cell next to the known ones and in between.
    xs, ys = zip(*out.land)
    for y in range(min(ys) - 3, max(ys) + 4, 3):
        for x in range(min(xs) - 2, max(xs) + 3):
            if (x + y // 3) % 2 == 0 and (x, y) not in out.land and _terrain(image, out, (x, y)) == "desert":
                out.land[x, y] = "desert"
    _pieces(image, out)
    out.robber = _robber(image, out)
    _harbors(image, out)
    out.dice = _dice(image, side)
    return out


def _around(image: np.ndarray, s: Screen, cell: Cell) -> np.ndarray:
    """Pixels of the tile's ground, away from its token, its picture and its rim."""
    x, y = s.at(*cell)
    spots = [(-.55, .2), (.55, .2), (-.5, -.12), (.5, -.12), (0, .66), (-.35, -.4), (.35, -.4)]
    return np.stack([np.median(p, 0) if len(p := _patch(image, x + a * s.side, y + b * s.side, .05 * s.side, .05 * s.side)) else
                     np.zeros(3) for a, b in spots])


def _terrain(image: np.ndarray, s: Screen, cell: Cell, token: bool = False) -> str | None:
    name, share = _named(_around(image, s, cell), LAND if token else {**LAND, "cloud": CLOUD})
    return name if share >= (.4 if token else .7) else None


# ---- The standard island ----------------------------------------------------------------------------------------------


def standard(s: Screen) -> dict | None:
    """The screen in the engine's numbering, or None if it shows another shape or a part of the island."""
    here = sorted(s.land, key=lambda c: (c[1], c[0]))
    if len(here) != 19:
        return None
    dx, dy = here[0][0] - TILE_XY[0][0], here[0][1] - TILE_XY[0][1]
    if [(x - dx, y - dy) for x, y in here] != [tuple(t) for t in TILE_XY]:
        return None
    corner = {tuple(xy): i for i, xy in enumerate(VERTEX_XY)}
    edge = {(VERTEX_XY[a][0] + VERTEX_XY[b][0], VERTEX_XY[a][1] + VERTEX_XY[b][1]): i for i, (a, b) in enumerate(EDGE_VERTICES)}
    return dict(
        resources=[RESOURCE[s.land[c]] for c in here], numbers=[s.numbers.get(c, 0) for c in here],
        robber=here.index(s.robber) if s.robber else None,
        towns={corner[x - dx, y - dy]: color for (x, y), color in s.towns.items()},
        cities={corner[x - dx, y - dy] for x, y in s.cities}, dice=s.dice,
        harbors={edge[x - 2 * dx, y - 2 * dy]: RESOURCE.get(kind, 5) for (x, y), kind in s.harbors.items()},
        roads={edge[x - 2 * dx, y - 2 * dy]: color for (x, y), color in s.roads.items()})


# ---- Pieces -----------------------------------------------------------------------------------------------------------


def _painted(pixels: np.ndarray, paint: dict[str, tuple] = PAINT) -> tuple[str | None, float]:
    """The player's colour that covers these pixels, unless they look more like the board."""
    name, share = _named(pixels, {**paint, **{"-" + k: v for k, v in BACK.items()}})
    return (None, 0.) if name is None or name[0] == "-" else (name, share)


def _pieces(image: np.ndarray, s: Screen) -> None:
    corners, edges = set(), set()
    for x, y in s.land:
        ring = [(x, y - 2), (x + 1, y - 1), (x + 1, y + 1), (x, y + 2), (x - 1, y + 1), (x - 1, y - 1)]
        corners.update(ring)
        edges.update(((a[0] + b[0], a[1] + b[1]), max(a, b)) for a, b in zip(ring, ring[1:] + ring[:1]))
    for corner in corners:
        x, y = s.at(*corner)
        color, share = _painted(_patch(image, x, y - .1 * s.side, .17 * s.side, .13 * s.side))
        if share > .55:
            s.towns[corner] = color
            # A city has an annex on its right.
            annex, share = _painted(_patch(image, x + .29 * s.side, y + .02 * s.side, .04 * s.side, .05 * s.side))
            if annex == color and share > .5:
                s.cities.add(corner)
    for edge, end in edges:
        middle, (u, v) = s.at(edge[0] / 2, edge[1] / 2), s.at(*end)
        votes: Counter = Counter()
        for k in (-.3, -.15, 0, .15, .3):  # Along the road.
            x, y = middle[0] + k * (u - middle[0]), middle[1] + k * (v - middle[1])
            color, share = _painted(_patch(image, x, y, .05 * s.side, .05 * s.side), ROADS)
            if color and share > .3:  # Roads are narrow and have a dark rim.
                votes[color] += 1
        if votes and votes.most_common(1)[0][1] >= 3:
            s.roads[edge] = votes.most_common(1)[0][0]


def _harbors(image: np.ndarray, s: Screen) -> None:
    """A sign stands off the coast: its goods above, the rate on white below."""
    for x, y in s.land:
        for dx, dy in ((2, 0), (1, 3), (-1, 3), (-2, 0), (-1, -3), (1, -3)):
            if (x + dx, y + dy) in s.land:
                continue
            u, v = s.at(x + dx * (.5 + .9 / SQRT3), y + dy * (.5 + .9 / SQRT3))
            v -= .18 * s.side
            rate = _patch(image, u, v + .13 * s.side, .2 * s.side, .05 * s.side)
            if not len(rate) or (rate.min(1) > 200).mean() < .35:
                continue
            goods = np.concatenate([_patch(image, u + k * .2 * s.side, v - .2 * s.side, .04 * s.side, .08 * s.side) for k in (-1, 1)])
            name, share = _named(goods, SIGN)
            # Two stretches of coast can be equally near. The wooden piers lead to the right one.
            ends = [(dx / 2 - dy / 6, dy / 2 + dx / 2), (dx / 2 + dy / 6, dy / 2 - dx / 2)]
            piers = []
            for a, b in ends:
                p, q = s.at(x + a, y + b)
                spots = [_patch(image, p + k * (u - p), q + k * (v - q), .09 * s.side, .09 * s.side) for k in (.35, .45, .55)]
                piers.append(max(float((np.linalg.norm(spot - PIER, axis=1) < 45).mean()) if len(spot) else 0. for spot in spots))
            if share > .4 and min(piers) > .15:
                s.harbors[2 * x + dx, 2 * y + dy] = name


def _dice(image: np.ndarray, side: float) -> tuple[int, int] | None:
    """Two light grey squares side by side, with dark pips."""
    low, high = image.min(2), image.max(2)
    squares = []
    for x0, y0, x1, y1, size in blobs((low > 150) & (high < 225)):
        w, h = x1 - x0 + 1, y1 - y0 + 1
        if .55 * side < w < 1.1 * side and abs(w - h) < .12 * w and size > .55 * w * h:
            inside = high[y0:y1 + 1, x0:x1 + 1][int(.06 * h):int(.94 * h), int(.06 * w):int(.94 * w)] < 95
            pips = [b for b in blobs(inside) if .1 * w < b[2] - b[0] + 1 < .32 * w and abs((b[2] - b[0]) - (b[3] - b[1])) <= .06 * w + 1]
            if 1 <= len(pips) <= 6:
                squares.append((x0, y0, w, len(pips)))
    pairs = [(a, b) for a in squares for b in squares if 0 < b[0] - a[0] < 1.4 * a[2] and abs(a[1] - b[1]) < .1 * a[2] + 1]
    return (pairs[0][0][3], pairs[0][1][3]) if len(pairs) == 1 else None


def _robber(image: np.ndarray, s: Screen) -> Cell | None:
    """The tile whose left side is hidden by something."""
    hidden = {}
    for cell, land in s.land.items():
        x, y = s.at(*cell)
        ground = np.median(_around(image, s, cell), 0)
        spot = _patch(image, x - .47 * s.side, y - .2 * s.side, .12 * s.side, .3 * s.side)
        hidden[cell] = float((np.linalg.norm(spot - ground, axis=1) > NEAR).mean())
    cell = max(hidden, key=hidden.get)
    rest = sorted(hidden.values())[-2] if len(hidden) > 1 else 0
    return cell if hidden[cell] > .45 and hidden[cell] > 1.6 * rest else None
