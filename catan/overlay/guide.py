"""What to draw over the game: which button, card and spot belong to a move, the panel with the moves, and a free place for it.

Everything here works on plain pictures, so it can be tried without a screen.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from catan.engine.board import EDGE_VERTICES, TILE_XY, VERTEX_XY
from catan.table.screen import blobs, extremes
from catan.table.screen_coach import Layout

from .paint import Canvas

GOLD, INK, PAPER, SOFT = (255, 202, 101), (14, 34, 48), (255, 250, 240), (176, 196, 206)
PAINTS = dict(red=(232, 55, 58), blue=(60, 125, 220), green=(50, 200, 60), orange=(248, 150, 30), black=(110, 110, 114), white=(235, 235, 235),
              purple=(160, 85, 210))
SEA = (9, 103, 166)
# The row of buttons, counted from its right end.
END, CITY, SETTLEMENT, ROAD, DEVELOPMENT, TRADE = range(6)
BUTTON = dict(END_TURN=END, BUILD_CITY=CITY, BUILD_SETTLEMENT=SETTLEMENT, BUILD_ROAD=ROAD, BUY_DEV=DEVELOPMENT, OFFER=TRADE, TRADE=TRADE)

Box = tuple[float, float, float, float]  # Left, top, right and bottom.


@dataclass
class Mark:
    """One thing to point at. ``points`` is a shape on the board, otherwise ``box`` is framed."""

    box: Box
    points: list[tuple[float, float]] = field(default_factory=list)
    round: bool = False


def buttons(image: np.ndarray, layout: Layout) -> list[Box]:
    """The six buttons at the bottom, from right to left."""
    x0, y, w = layout.own
    half = 1.08 * w
    guess = [(cx - half, y - half, cx + half, y + half) for cx in (x0 - (5.9 + 2.37 * k) * w for k in range(6))]
    left, right = max(0, round(layout.left - 15.5 * w)), round(layout.left)
    row = image[round(y - .15 * w):round(y + .15 * w) + 1, left:right].astype(int)
    if not row.size:
        return guess
    solid = (np.abs(row - SEA).sum(2) > 60).mean(0) > .5
    steps = np.flatnonzero(np.diff(np.r_[False, solid, False].astype(int)))
    runs = [(left + a, left + b) for a, b in zip(steps[::2], steps[1::2]) if 1.8 * w < b - a < 2.6 * w]
    if len(runs) != 6:
        return guess
    return [(a, y - (b - a) / 2, b, y + (b - a) / 2) for a, b in reversed(runs)]


def answers(image: np.ndarray, layout: Layout) -> tuple[Box, Box] | None:
    """The buttons that accept and decline an offer: a green and a red sign of one size, side by side on something light."""
    w = layout.own[2]
    part = image[:, :round(layout.left)]
    r, g, b = (part[..., k].astype(np.int16) for k in range(3))
    signs = []
    for mask in ((g > 120) & (g - r > 45) & (g - b > 45), (r > 160) & (r - g > 80) & (r - b > 80)):
        found = []
        for x0, y0, x1, y1, size in blobs(mask):
            wide, tall = x1 - x0 + 1, y1 - y0 + 1
            if not (.25 * w < wide < 1.7 * w and .25 * w < tall < 1.7 * w and .55 < wide / tall < 1.8 and size > .15 * wide * tall):
                continue
            # Just outside the sign everything is light, or the plain color of its own button.
            rim = np.concatenate([part[max(0, y0 - 3):max(1, y0 - 1), x0:x1 + 1].reshape(-1, 3), part[y1 + 2:y1 + 4, x0:x1 + 1].reshape(-1, 3)])
            if len(rim) and (rim.min(1) > 170).mean() > .8:
                found.append((x0, y0, x1, y1))
        signs.append(found)
    pairs = []
    for a in signs[0]:
        for c in signs[1]:
            size = max(a[2] - a[0], c[2] - c[0])
            apart = abs((a[0] + a[2]) - (c[0] + c[2])) / 2
            if abs((a[1] + a[3]) - (c[1] + c[3])) / 2 < .25 * size and .8 * size < apart < 4 * size and abs((a[3] - a[1]) - (c[3] - c[1])) < .45 * size:
                pairs.append((a, c))
    if len(pairs) != 1:
        return None
    pad = .22 * w
    return tuple((a - pad, b - pad, c + pad, d + pad) for a, b, c, d in pairs[0])


def _corner(layout: Layout, v: int) -> Mark:
    x, y = layout.at(VERTEX_XY[v])
    r = .36 * layout.side
    return Mark((x - r, y - .1 * layout.side - r, x + r, y - .1 * layout.side + r), round=True)


def _road(layout: Layout, e: int) -> Mark:
    (ax, ay), (bx, by) = (layout.at(VERTEX_XY[v]) for v in EDGE_VERTICES[e])
    dx, dy = bx - ax, by - ay
    long = (dx * dx + dy * dy) ** .5
    dx, dy = dx / long, dy / long
    a, b, r = .14 * long, .86 * long, .15 * layout.side
    points = [(ax + a * dx - r * dy, ay + a * dy + r * dx), (ax + b * dx - r * dy, ay + b * dy + r * dx),
              (ax + b * dx + r * dy, ay + b * dy - r * dx), (ax + a * dx + r * dy, ay + a * dy - r * dx)]
    return _outline(points)


def _tile(layout: Layout, t: int) -> Mark:
    x, y = TILE_XY[t]
    # A little inside the tile's rim.
    middle = layout.at((x, y))
    ring = [layout.at(p) for p in ((x, y - 2), (x + 1, y - 1), (x + 1, y + 1), (x, y + 2), (x - 1, y + 1), (x - 1, y - 1))]
    return _outline([(middle[0] + .9 * (p - middle[0]), middle[1] + .9 * (q - middle[1])) for p, q in ring])


def _outline(points: list[tuple[float, float]]) -> Mark:
    xs, ys = zip(*points)
    return Mark((min(xs), min(ys), max(xs), max(ys)), points)


def _cards(layout: Layout, kind: int) -> list[Mark]:
    if kind not in layout.hand:
        return []
    right, top = layout.hand[kind]
    w = layout.own[2]
    return [Mark((right - 1.22 * w, top - .06 * w, right + .08 * w, top + 1.78 * w))]


def marks(move: dict, image: np.ndarray, layout: Layout) -> list[Mark]:
    """What to press or click for a move, in this order."""
    kind, a = move["kind"], move["a"]
    if kind in BUTTON:
        out = [Mark(buttons(image, layout)[BUTTON[kind]])]
        if kind == "BUILD_ROAD":
            out.append(_road(layout, a))
        elif kind in ("BUILD_SETTLEMENT", "BUILD_CITY"):
            out.append(_corner(layout, a))
        elif kind == "TRADE":
            out += _cards(layout, a)
        elif kind == "OFFER":
            for r, n in enumerate((move.get("event") or {}).get("give", [])):
                out += _cards(layout, r) if n else []
        return out
    if kind == "ROLL":
        return [Mark((*(v - 6 for v in layout.dice[:2]), *(v + 6 for v in layout.dice[2:])))] if layout.dice else []
    if kind in ("ACCEPT", "DECLINE"):
        found = answers(image, layout)
        return [Mark(found[kind == "DECLINE"])] if found else []
    if kind == "MOVE_ROBBER":
        return [_tile(layout, a)]
    if kind == "DISCARD":
        return _cards(layout, a)
    if kind.startswith("PLAY_"):
        return _cards(layout, 5)
    return []


def opening(move: dict, layout: Layout) -> list[Mark]:
    """In the first two rounds the game asks for the place alone."""
    return [_road(layout, move["a"])] if move["kind"] == "BUILD_ROAD" else [_corner(layout, move["a"])] if move["kind"] == "BUILD_SETTLEMENT" else []


def draw_marks(found: list[Mark], scale: float) -> tuple[np.ndarray, int, int] | None:
    """The frames as one picture, and where it goes."""
    if not found:
        return None
    room = 26 * scale
    x0, y0 = (int(min(m.box[k] for m in found) - room) for k in (0, 1))
    x1, y1 = (int(max(m.box[k] for m in found) + room) for k in (2, 3))
    canvas = Canvas(x1 - x0, y1 - y0)
    for i, mark in enumerate(found):
        a, b, c, d = (v - o for v, o in zip(mark.box, (x0, y0, x0, y0)))
        for width, color in ((13, (*GOLD, 60)), (8, (*INK, 215)), (4, GOLD)):
            line = dict(line=color, width=width * scale)
            if mark.points:
                canvas.polygon([(x - x0, y - y0) for x, y in mark.points], **line)
            else:
                canvas.box(a, b, c - a, d - b, (c - a) / 2 if mark.round else 9 * scale, **line)
        if len(found) > 1:  # In which order.
            x, y, r = c - 2 * scale, b + 2 * scale, 11 * scale
            canvas.dot(x, y, r, GOLD, INK, 2 * scale)
            size = 15 * scale
            wide, tall = canvas.measure(str(i + 1), size, True)
            canvas.text(x - wide / 2, y - tall / 2, str(i + 1), size, INK, True)
    return canvas.done(), x0, y0


@dataclass
class Panel:
    title: str = "Looking for your game…"
    color: str | None = None  # Of the player whose turn it is.
    heading: str = ""
    moves: list[tuple[str, str, str]] = field(default_factory=list)  # What to do, why, and the chance to win.
    chosen: int = 0
    ask: list[tuple[str, str]] = field(default_factory=list)  # A small button's name and what it says to the coach.
    question: str = ""
    lines: list[str] = field(default_factory=list)


WIDTH, GRIP = 292, 34


def draw_panel(panel: Panel, scale: float) -> tuple[np.ndarray, list[tuple[Box, str]]]:
    """The panel, and what a click on each part means."""
    trial = Canvas(1, 1)
    height, _ = _panel(trial, panel, scale)
    canvas = Canvas(round(WIDTH * scale), round(height))
    canvas.box(1, 1, canvas.width - 2, canvas.height - 2, 14 * scale, (*INK, 242), (*GOLD, 150), 1.5 * scale)
    _, spots = _panel(canvas, panel, scale)
    return canvas.done(), spots


def _panel(c: Canvas, panel: Panel, s: float) -> tuple[float, list[tuple[Box, str]]]:
    pad, wide = 14 * s, WIDTH * s
    spots: list[tuple[Box, str]] = [((wide - GRIP * s, 0, wide, GRIP * s), "stop")]
    y, x = 10 * s, pad
    if panel.color:
        c.dot(x + 6 * s, y + 10 * s, 6 * s, PAINTS.get(panel.color, SOFT))
        x += 20 * s
    c.text(x, y, panel.title, 14.5 * s, PAPER, True, wide - x - GRIP * s)
    k, m = wide - 19 * s, 20 * s
    for d in (1, -1):
        c.polygon([(k - 4.5 * s, m - 4.5 * s * d), (k, m), (k + 4.5 * s, m + 4.5 * s * d), (k, m)], line=SOFT, width=1.8 * s)
    y += max(24 * s, c.measure(panel.title, 14.5 * s, True, wide - x - GRIP * s)[1] + 4 * s)
    if panel.question:
        y += 2 * s
        y += c.text(pad, y, panel.question, 13 * s, SOFT, width=wide - 2 * pad) + 4 * s
    if panel.ask:
        x = pad
        for name, says in panel.ask:
            w = c.measure(name, 13 * s, True)[0] + 22 * s
            if x + w > wide - pad and x > pad:
                x, y = pad, y + 33 * s
            c.box(x, y, w, 27 * s, 8 * s, (*PAPER, 28), (*PAPER, 90), s)
            c.text(x + 11 * s, y + 4.5 * s, name, 13 * s, PAPER, True)
            spots.append(((x, y, x + w, y + 27 * s), says))
            x += w + 8 * s
        y += 34 * s
    if panel.heading:
        y += c.text(pad, y, panel.heading, 12 * s, GOLD, True, wide - 2 * pad) + 5 * s
    for i, (label, reason, chance) in enumerate(panel.moves):
        main = i == panel.chosen
        x, right = pad + 27 * s, wide - pad - (44 * s if chance else 0)
        h = c.measure(label, 14 * s, True, right - x)[1]
        more = c.measure(reason, 12 * s, width=right - x)[1] + 1 * s if reason and main else 0
        if main:
            c.box(6 * s, y - 4 * s, wide - 12 * s, h + more + 9 * s, 9 * s, (*GOLD, 34))
        c.dot(pad + 9 * s, y + 10 * s, 10 * s, GOLD if main else (*PAPER, 40))
        w = c.measure(str(i + 1), 13 * s, True)[0]
        c.text(pad + 9 * s - w / 2, y + 1 * s, str(i + 1), 13 * s, INK if main else PAPER, True)
        c.text(x, y, label, 14 * s, PAPER, True, right - x)
        if more:
            c.text(x, y + h + 1 * s, reason, 12 * s, SOFT, width=right - x)
        if chance:
            w = c.measure(chance, 14 * s, True)[0]
            c.text(wide - pad - w, y, chance, 14 * s, GOLD if main else PAPER, True)
        spots.append(((0, y - 4 * s, wide, y + h + more + 5 * s), f"move {i}"))
        y += h + more + 11 * s
    for line in panel.lines:
        y += c.text(pad, y, line, 12 * s, SOFT, width=wide - 2 * pad) + 4 * s
    return y + 8 * s, spots


def busy(image: np.ndarray, layout: Layout, cell: int = 8) -> np.ndarray:
    """Which squares of the picture show something. The rest is plain, such as the sea. Panels and what lies above the game count too."""
    h, w = image.shape[0] // cell, image.shape[1] // cell
    low, high = extremes(image[:h * cell, :w * cell])
    parts = [a.reshape(h, cell, w, cell) for a in (low, high)]
    out = np.maximum(*(a.max((1, 3)).astype(int) - a.min((1, 3)) for a in parts)) > 60
    top = layout.at((0, TILE_XY[0][1]))[1] - 2.6 * layout.side
    out[:max(0, int(top // cell))] = True
    out[:, int(layout.left // cell):] = True
    # The island itself, whose tiles are plain in places.
    mx, my = layout.at(TILE_XY[9])
    yy, xx = np.ogrid[:h, :w]
    out |= np.hypot((xx + .5) * cell - mx, (yy + .5) * cell - my) < 4.5 * layout.side
    return out


def place(taken: np.ndarray, width: float, height: float, near: tuple[float, float], old: tuple[int, int] | None = None, cell: int = 8,
          ) -> tuple[int, int, bool]:
    """Left and top of a free area for the panel, and whether it is really free. It stays where it was if that is still free."""
    w, h = int(np.ceil(width / cell)) + 1, int(np.ceil(height / cell)) + 1
    rows, columns = taken.shape
    if w >= columns or h >= rows:
        return 0, 0, False
    total = np.pad(taken.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    covered = total[h:, w:] - total[:-h, w:] - total[h:, :-w] + total[:-h, :-w]
    if old:
        y, x = min(old[1] // cell, covered.shape[0] - 1), min(old[0] // cell, covered.shape[1] - 1)
        if covered[y, x] <= .02 * w * h:
            return old[0], old[1], True
    yy, xx = np.mgrid[:covered.shape[0], :covered.shape[1]]
    away = np.hypot((xx + w / 2) * cell - near[0], (yy + h / 2) * cell - near[1])
    best = np.unravel_index(int((covered * 1e4 + away).argmin()), covered.shape)
    return int(best[1]) * cell + cell // 2, int(best[0]) * cell + cell // 2, bool(covered[best] == 0)
