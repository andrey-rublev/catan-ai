"""Read a photo of the table: find the island, straighten it, and say what stands where. Needs OpenCV alone."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from .geometry import CORNERS, EDGES, FLAT, HARBORS, SIZE, TILES, VERTICES, project, rotation, to_flat, turned

MODELS = Path(__file__).with_name("models")
LOCATOR_SIZE = 384
DICE_SIZE, DICE_SPAN = 192, 2.6  # Pixels and board units of a close-up of the dice.
HEADS = dict(terrain=6, number=11, robber=1, building=3, color=8, road=1, harbor=7, seen=1)
NUMBERS = (0, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12)
COLORS = ("red", "blue", "white", "orange", "green", "brown", "yellow", "black")
FOUND = .45  # Below this fit there is no board in the picture.
BAG = dict(terrain=(4, 3, 4, 4, 3, 1), number=(1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1), harbor=(21, 1, 1, 1, 1, 1, 4))
_lock = Lock()


class Missing(RuntimeError):
    """OpenCV or the trained networks are not installed."""


@lru_cache
def _net(name: str) -> cv2.dnn.Net:
    path = MODELS / f"{name}.onnx"
    if not path.is_file():
        raise Missing(f"The camera model {path.name} is missing")
    # OpenCV cannot open paths with unusual letters, so hand it the bytes.
    return cv2.dnn.readNetFromONNX(np.frombuffer(path.read_bytes(), np.uint8))


def _run(name: str, images: np.ndarray) -> np.ndarray:
    x = images.astype(np.float32).transpose(0, 3, 1, 2) / 127.5 - 1
    with _lock:
        net = _net(name)
        net.setInput(x)
        return net.forward()


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


@dataclass
class Die:
    at: np.ndarray  # Board units.
    pixel: np.ndarray
    value: int
    confidence: float


@dataclass
class Reading:
    """Probabilities for everything on the island, in the engine's order of tiles, corners and edges."""

    fit: float
    homography: np.ndarray  # Board units to pixels.
    terrain: np.ndarray  # 19 x 6, the desert last.
    number: np.ndarray  # 19 x 11, see NUMBERS.
    robber: np.ndarray  # 19
    building: np.ndarray  # 54 x 3: nothing, settlement, city.
    owner: np.ndarray  # 54 x 8
    road: np.ndarray  # 72
    paint: np.ndarray  # 72 x 8
    harbor: np.ndarray  # 30 x 7: none, five kinds, any.
    see_tiles: np.ndarray
    see_vertices: np.ndarray
    see_edges: np.ndarray
    dice: list[Die] = field(default_factory=list)

    def turned(self, k: int) -> Reading:
        """The same photo with the island numbered from another side."""
        if not k % 6:
            return self
        t, v, e, h = (turned(p, k) for p in (TILES, VERTICES, EDGES, HARBORS))

        def move(values: np.ndarray, to: np.ndarray) -> np.ndarray:
            out = np.empty_like(values)
            out[to] = values
            return out

        spin = rotation(k)
        return Reading(
            self.fit, self.homography @ np.linalg.inv(spin), move(self.terrain, t), move(self.number, t), move(self.robber, t),
            move(self.building, v), move(self.owner, v), move(self.road, e), move(self.paint, e), move(self.harbor, h),
            move(self.see_tiles, t), move(self.see_vertices, v), move(self.see_edges, e),
            [Die(project(spin, d.at[None])[0], d.pixel, d.value, d.confidence) for d in self.dice])

    def like(self, resources: list[int], numbers: list[int]) -> float:
        """How well the land matches a known island."""
        land = np.array([5 if r < 0 else r for r in resources])
        token = np.array([NUMBERS.index(n) for n in numbers])
        p = np.log(self.terrain[range(19), land] + 1e-3) + np.log(self.number[range(19), token] + 1e-3)
        return float((p * self.see_tiles).sum() / max(1., self.see_tiles.sum()))

    def facing(self, resources: list[int], numbers: list[int]) -> Reading:
        """Turned so that it matches the known island."""
        return max((self.turned(k) for k in range(6)), key=lambda r: r.like(resources, numbers))


# ---- Finding the island -----------------------------------------------------------------------------------------------


def _peaks(heat: np.ndarray, least: float, most: int) -> np.ndarray:
    """Local maxima as x, y, score in heat map cells, refined between cells."""
    top = (heat == cv2.dilate(heat, np.ones((5, 5), np.uint8))) & (heat > least)
    ys, xs = np.nonzero(top)
    order = np.argsort(-heat[ys, xs])[:most]
    out = []
    for y, x in zip(ys[order], xs[order]):
        y0, x0 = max(0, y - 1), max(0, x - 1)
        patch = heat[y0:y + 2, x0:x + 2]
        yy, xx = np.mgrid[y0:y0 + patch.shape[0], x0:x0 + patch.shape[1]]
        out.append(((xx * patch).sum() / patch.sum(), (yy * patch).sum() / patch.sum(), heat[y, x]))
    return np.array(out).reshape(-1, 3)


def _at(heat: np.ndarray, points: np.ndarray) -> np.ndarray:
    grid = points.astype(np.float32)[None]
    return cv2.remap(heat, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)[0]


def _fit(tiles: np.ndarray, vertices: np.ndarray, h: np.ndarray) -> float:
    with np.errstate(all="ignore"):
        a, b = project(h, TILES), project(h, VERTICES)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return 0.
    return float(_at(tiles, a).mean() + _at(vertices, b).mean()) / 2


def _place(corner: np.ndarray, tiles: np.ndarray, vertices: np.ndarray) -> tuple[np.ndarray | None, float]:
    """The homography from board units to heat map cells."""
    found = _peaks(corner, .15, 7)
    if len(found) < 4:
        return None, 0.
    best, score = None, 0.
    for count in range(min(6, len(found)), 3, -1):
        for chosen in combinations(range(len(found)), count):
            p = found[list(chosen), :2]
            p = p[np.argsort(np.arctan2(*(p - p.mean(0)).T[::-1]))]  # Clockwise on screen, like CORNERS.
            for spots in combinations(range(6), count):
                if spots[0]:
                    break  # The island looks the same from six sides, so the first corner is free.
                h, _ = cv2.findHomography(CORNERS[list(spots)], p)
                if h is None:
                    continue
                value = _fit(tiles, vertices, h)
                if value > score:
                    best, score = h, value
        if score > .5:
            break
    if best is None:
        return None, 0.
    marks = [(TILES, _peaks(tiles, .2, 40)), (VERTICES, _peaks(vertices, .2, 90))]
    for _ in range(3):
        source, target = [], []
        for points, peaks in marks:
            if not len(peaks):
                continue
            at = project(best, points)
            far = np.linalg.norm(at[:, None] - peaks[None, :, :2], axis=2)
            near = far.argmin(1)
            step = np.linalg.norm(project(best, points + [.3, 0]) - at, axis=1)
            keep = far[range(len(at)), near] < np.maximum(1.5, step)
            source.append(points[keep])
            target.append(peaks[near[keep], :2])
        if sum(map(len, source)) < 8:
            break
        h, _ = cv2.findHomography(np.concatenate(source), np.concatenate(target), cv2.RANSAC, 1.2)
        if h is None:
            break
        value = _fit(tiles, vertices, h)
        if value < score - .02:
            break
        best, score = h, max(score, value)
    return best, score


def _dice(image: np.ndarray, h: np.ndarray, heat: np.ndarray, scale: float) -> list[Die]:
    """Look closely around each place where the locator suspects a die. Two dice may look like one from afar."""
    inverse, dice = np.linalg.inv(h), []
    for x, y, _ in _peaks(heat, .12, 4):
        middle = (np.array([x, y]) + .5) * 4 / scale
        m = closeup(h, middle)
        area = cv2.warpAffine(image, m, (DICE_SIZE, DICE_SIZE), flags=cv2.INTER_LINEAR)
        values = sigmoid(_run("dice", area[None])[0])
        for u, v, peak in _peaks(values.max(0), .3, 4):
            shares = np.stack([_at(m, np.array([[u, v]]))[0] for m in values]) ** 2  # Squared: 99% right from .8 up.
            pixel = project(np.linalg.inv(np.vstack([m, [0, 0, 1]])), np.array([[(u + .5) * 4, (v + .5) * 4]]))[0]
            sure = float(min(1, 2 * peak) * shares.max() / shares.sum())
            dice.append(Die(project(inverse, pixel[None])[0], pixel, int(shares.argmax()) + 1, sure))
    out: list[Die] = []
    for die in sorted(dice, key=lambda d: -d.confidence):
        if all(np.linalg.norm(die.at - d.at) > .22 for d in out):
            out.append(die)
    return out[:2]


def closeup(h: np.ndarray, at: np.ndarray, angle: float = 0., zoom: float = 1.) -> np.ndarray:
    """The affine map from the photo to a square close-up around a pixel, at the board's scale there."""
    home = project(np.linalg.inv(h), at[None])[0]
    around = project(h, home + np.array([[0, 0], [.3, 0], [0, .3]]))
    unit = float(np.linalg.norm(around[1:] - around[0], axis=1).mean() / .3)
    m = cv2.getRotationMatrix2D((float(at[0]), float(at[1])), angle, zoom * DICE_SIZE / DICE_SPAN / unit)
    m[:, 2] += DICE_SIZE / 2 - at
    return m


# ---- Reading it -------------------------------------------------------------------------------------------------------


def straighten(image: np.ndarray, h: np.ndarray) -> np.ndarray:
    return cv2.warpPerspective(image, FLAT @ np.linalg.inv(h), (SIZE, SIZE), flags=cv2.INTER_LINEAR)


def look(image: np.ndarray) -> Reading | None:
    """Everything in one photo (BGR), or None if no whole island is in it. Which side is up is arbitrary."""
    scale = LOCATOR_SIZE / max(image.shape[:2])
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)[:LOCATOR_SIZE, :LOCATOR_SIZE]
    box = np.zeros((LOCATOR_SIZE, LOCATOR_SIZE, 3), np.uint8)
    box[:small.shape[0], :small.shape[1]] = small
    corner, tiles, vertices, dice = sigmoid(_run("locator", box[None])[0])
    cells, fit = _place(corner, tiles, vertices)
    if cells is None or fit < FOUND:
        return None
    to_pixels = np.array([[4 / scale, 0, 2 / scale], [0, 4 / scale, 2 / scale], [0, 0, 1]])
    h = to_pixels @ cells
    reading = _read(straighten(image, h), h, fit)
    reading.dice = _dice(image, h, dice, scale)
    return reading


def _read(flat: np.ndarray, h: np.ndarray, fit: float) -> Reading:
    maps = _run("reader", flat[None])[0]
    parts, start = {}, 0
    for name, n in HEADS.items():
        parts[name] = maps[start:start + n]
        start += n

    def pick(name: str, points: np.ndarray) -> np.ndarray:
        at = ((to_flat(points)) / 8 - .5).astype(np.float32)[None]
        return np.stack([cv2.remap(m, at, None, cv2.INTER_LINEAR)[0] for m in parts[name]], 1)

    def yes(name: str, points: np.ndarray) -> np.ndarray:
        return sigmoid(pick(name, points)[:, 0])

    return Reading(
        fit, h, softmax(pick("terrain", TILES)), softmax(pick("number", TILES)), yes("robber", TILES),
        softmax(pick("building", VERTICES)), softmax(pick("color", VERTICES)), yes("road", EDGES), softmax(pick("color", EDGES)),
        softmax(pick("harbor", HARBORS)), yes("seen", TILES), yes("seen", VERTICES), yes("seen", EDGES))


# ---- Using what a game's box holds --------------------------------------------------------------------------------------


def assign(cost: np.ndarray) -> np.ndarray:
    """The cheapest one-to-one assignment of rows to columns (the Hungarian method)."""
    n, m = cost.shape
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    match, way = np.zeros(m + 1, int), np.zeros(m + 1, int)
    for i in range(1, n + 1):
        match[0], j0 = i, 0
        least, used = np.full(m + 1, np.inf), np.zeros(m + 1, bool)
        while True:
            used[j0] = True
            row = match[j0]
            slack = cost[row - 1] - u[row] - v[1:]
            better = ~used[1:] & (slack < least[1:])
            least[1:][better] = slack[better]
            way[1:][better] = j0
            j1 = int(np.where(used, np.inf, least).argmin())
            step = least[j1]
            u[match[used]] += step
            v[used] -= step
            least[~used] -= step
            j0 = j1
            if match[j0] == 0:
                break
        while j0:
            match[j0], j0 = match[way[j0]], way[j0]
    out = np.empty(n, int)
    for j in range(1, m + 1):
        if match[j]:
            out[match[j] - 1] = j - 1
    return out


def share(p: np.ndarray, bag: tuple[int, ...]) -> np.ndarray:
    """The likeliest classes that use up exactly the pieces in the box."""
    slots = np.repeat(np.arange(len(bag)), bag)
    return slots[assign(-np.log(p[:, slots] + 1e-6))]


@dataclass
class IslandGuess:
    resources: list[int]
    numbers: list[int]
    harbors: list[int]  # For each of the 30 coast edges: -1 none, 0-4 a resource, 5 any.
    robber: int
    doubt_tiles: list[int]  # Worth a look by the person.
    doubt_harbors: list[int]


def island(reading: Reading) -> IslandGuess:
    """The island, assuming the pieces of a standard set."""
    terrain = share(reading.terrain, BAG["terrain"])
    desert = int(np.flatnonzero(terrain == 5)[0])
    number = reading.number.copy()
    number[:, 0], number[desert], number[desert, 0] = 1e-6, 1e-6, 1
    number = share(number, BAG["number"])
    harbor = share(reading.harbor, BAG["harbor"])
    sure = np.minimum(reading.terrain[range(19), terrain], np.where(terrain == 5, 1, reading.number[range(19), number]))
    return IslandGuess(
        [-1 if t == 5 else int(t) for t in terrain], [NUMBERS[n] for n in number], [int(x) - 1 for x in harbor],
        int(reading.robber.argmax()), np.flatnonzero(sure < .8).tolist(),
        np.flatnonzero(reading.harbor[range(30), harbor] < .7).tolist())


def pieces(reading: Reading, colors: list[str]) -> dict[str, list[int]]:
    """Owners of corners and edges by player, -1 for none, given each player's colour."""
    at = [COLORS.index(c) for c in colors]
    building = reading.building.argmax(1)
    owner = reading.owner[:, at].argmax(1)
    road = np.where(reading.road > .5, reading.paint[:, at].argmax(1), -1)
    return dict(buildings=building.tolist(), owners=np.where(building > 0, owner, -1).tolist(), roads=road.tolist())


def colors_seen(reading: Reading) -> list[tuple[str, float]]:
    """Which piece colours are on the board, with their number of pieces."""
    count = (reading.owner * (1 - reading.building[:, :1])).sum(0) + (reading.paint * reading.road[:, None]).sum(0)
    return sorted(((c, round(float(n), 1)) for c, n in zip(COLORS, count) if n > .6), key=lambda x: -x[1])
