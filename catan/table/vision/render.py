"""Synthetic photos of a hex-island set, for training and for measuring. No real or official artwork is used.

Every scene draws its own island, paint, fonts, camera, light, clutter and hands. ``Style.heldout`` scenes use fonts,
hues, table tops and piece shapes that training scenes never show, so that a score on them says a little more.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from catan.engine import Board
from catan.engine.board import COAST, EDGE_VERTICES, HARBOR_EDGES, TILE_VERTICES, VERTEX_NEIGHBORS

from .geometry import EDGE_ANGLES, EDGES, HARBORS, TILES, VERTICES, project

COLORS = ("red", "blue", "white", "orange", "green", "brown", "yellow", "black")
# Hue 0-180, saturation and value ranges in OpenCV's HSV.
PAINT = {
    "red": ((-6, 5), (185, 245), (130, 215)), "blue": ((103, 120), (160, 245), (90, 205)),
    "white": ((10, 35), (4, 40), (205, 250)), "orange": ((9, 17), (195, 250), (205, 250)),
    "green": ((55, 80), (140, 235), (70, 150)), "brown": ((7, 14), (110, 190), (60, 115)),
    "yellow": ((25, 31), (190, 250), (215, 250)), "black": ((0, 180), (0, 50), (22, 52)),
}
LAND = {  # Wood, brick, sheep, wheat, ore, desert.
    0: ((48, 78), (110, 220), (45, 110)), 1: ((4, 14), (140, 225), (130, 205)), 2: ((36, 52), (110, 200), (150, 220)),
    3: ((20, 28), (150, 235), (195, 245)), 4: ((95, 140), (8, 65), (105, 170)), 5: ((15, 25), (55, 125), (185, 230)),
}
FONTS = ("arialbd.ttf", "georgiab.ttf", "timesbd.ttf", "verdanab.ttf", "trebucbd.ttf", "calibrib.ttf", "tahomabd.ttf")
HELDOUT_FONTS = ("cambriab.ttf", "constanb.ttf", "corbelb.ttf", "segoeuib.ttf", "palab.ttf")
TEX = 96  # Texture pixels per unit.
HALF = 6.6  # Half the texture's width in units.


@dataclass
class Scene:
    """What a photo shows. Colours are indices into ``COLORS``, -1 means empty."""

    resources: list[int]
    numbers: list[int]
    harbors: list[int]  # Per coast edge, in COAST order: -1 none, 0-4 a resource, 5 any.
    owners: list[int] = field(default_factory=lambda: [-1] * 54)
    buildings: list[int] = field(default_factory=lambda: [0] * 54)
    roads: list[int] = field(default_factory=lambda: [-1] * 72)
    robber: int = 0
    dice: tuple[int, ...] = ()


@dataclass
class Photo:
    image: np.ndarray  # BGR
    homography: np.ndarray  # Board units to pixels.
    scene: Scene
    dice: list[tuple[float, float, float, int]]  # Centre, size in pixels, value.
    covered: np.ndarray  # Mask of hands and other things over the board.


def random_scene(rng: np.random.Generator, colors: int = 4, pieces: float | None = None) -> Scene:
    board = Board.generate(int(rng.integers(1 << 30)), separate_red=bool(rng.random() < .7))
    harbors = [-1] * 30
    shift = int(rng.integers(30)) if rng.random() < .4 else int(rng.integers(6)) * 5
    for e, port in zip(HARBOR_EDGES, board.harbors):
        harbors[(COAST.index(e) + shift) % 30] = port
    scene = Scene(list(board.resources), list(board.numbers), harbors, robber=board.resources.index(-1))
    palette = rng.permutation(4) if rng.random() < .6 else rng.permutation(8)
    amount = rng.random() if pieces is None else pieces
    for color in palette[:colors].tolist():
        for _ in range(int(round(2 + 7 * amount * rng.random())) if amount else 0):
            free = [v for v in range(54) if scene.owners[v] < 0 and all(scene.owners[u] < 0 for u in VERTEX_NEIGHBORS[v])]
            if not free:
                break
            v = int(rng.choice(free))
            scene.owners[v], scene.buildings[v] = color, 1 + int(rng.random() < .35)
        own = {v for v, o in enumerate(scene.owners) if o == color}
        for _ in range(int(round(2 + 13 * amount * rng.random())) if amount else 0):
            near = [e for e, (a, b) in enumerate(EDGE_VERTICES) if scene.roads[e] < 0 and (a in own or b in own)]
            if not near:
                break
            e = int(rng.choice(near))
            scene.roads[e] = color
            own.update(EDGE_VERTICES[e])
    if rng.random() < .6:
        scene.robber = int(rng.integers(19))
    scene.dice = tuple(int(x) for x in rng.integers(1, 7, 2 if rng.random() < .8 else 0))
    return scene


@lru_cache(maxsize=64)
def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    folder = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for candidate in (folder / name, "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(str(candidate), size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _paint(rng: np.random.Generator, ranges, shift: float = 0.) -> tuple[int, int, int]:
    h, s, v = (rng.uniform(*r) for r in ranges)
    return hsv(h + shift, s, v)


def hsv(h: float, s: float, v: float) -> tuple[int, int, int]:
    pixel = np.uint8([[[int(h) % 180, int(np.clip(s, 0, 255)), int(np.clip(v, 0, 255))]]])
    return tuple(int(x) for x in cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0])


def _shade(color, factor: float) -> tuple[int, int, int]:
    return tuple(int(np.clip(c * factor, 0, 255)) for c in color)


def _noise(rng: np.random.Generator, size: tuple[int, int], cell: int) -> np.ndarray:
    small = rng.random((max(2, size[0] // cell), max(2, size[1] // cell)), np.float32)
    return cv2.resize(small, size[::-1], interpolation=cv2.INTER_CUBIC)


class Style:
    """How one physical set and one room look."""

    def __init__(self, rng: np.random.Generator, heldout: bool = False):
        self.heldout = heldout
        self.font = str(rng.choice(HELDOUT_FONTS if heldout else FONTS))
        shift = rng.uniform(4, 7) * rng.choice([-1, 1]) if heldout else rng.uniform(-3, 3)
        self.land = {k: _paint(rng, v, shift * (k != 4)) for k, v in LAND.items()}
        self.paint = {c: _paint(rng, PAINT[c]) for c in COLORS}
        self.sea = _paint(rng, ((92, 112), (120, 225), (110, 215)))
        self.token = _paint(rng, ((14, 30), (8, 75), (205, 252)))
        self.flat = rng.random() < .25
        self.detail = rng.uniform(.7, 1.3)
        self.gap = rng.uniform(.93, .99)
        self.radius = rng.uniform(.24, .33)
        self.pips = rng.random() < .93
        self.upright = rng.random() < .5  # All tokens face one side.
        self.robber = _paint(rng, ((0, 30), (0, 60), (25, 130))) if rng.random() < .75 else _paint(rng, LAND[5])
        self.die = [(245, 245, 240), _paint(rng, PAINT["red"]), _paint(rng, PAINT["yellow"]), (235, 240, 245)]
        self.size = rng.uniform(.88, 1.15) * (1.08 if heldout else 1)


def _text(canvas: np.ndarray, text: str, at: np.ndarray, height: float, angle: float, color, font: str) -> None:
    size = max(6, int(height * 1.35))
    box = _font(font, size).getbbox(text)
    w, h = box[2] - box[0] + 4, box[3] - box[1] + 4
    mask = Image.new("L", (w, h))
    ImageDraw.Draw(mask).text((2 - box[0], 2 - box[1]), text, 255, _font(font, size))
    m = cv2.getRotationMatrix2D((w / 2, h / 2), -angle, 1)
    side = int(np.hypot(w, h)) + 2
    m[:, 2] += side / 2 - np.array([w / 2, h / 2])
    alpha = cv2.warpAffine(np.array(mask), m, (side, side))[..., None] / 255.
    x, y = (np.asarray(at) - side / 2).round().astype(int)
    patch = canvas[y:y + side, x:x + side]
    if patch.shape[:2] == (side, side):
        patch[:] = (patch * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)


def _land(rng: np.random.Generator, canvas: np.ndarray, r: int, style: Style, center: np.ndarray) -> None:
    corners = np.array([[np.sin(a), -np.cos(a)] for a in np.arange(6) * np.pi / 3])
    outline = ((TILES[0] * 0 + center + corners * style.gap + HALF) * TEX).round().astype(np.int32)
    x, y = outline.min(0) - 2
    w, h = outline.max(0) - outline.min(0) + 5
    base = np.array(style.land[r], np.float32)
    patch = np.full((h, w, 3), base, np.float32)
    patch *= (1 + (.16 if style.flat else .42) * (_noise(rng, (h, w), 22) - .5))[..., None]
    angle = rng.random() * np.pi
    spots = rng.random((60, 2)) * [w, h]
    d = style.detail
    if not style.flat or r == 3:
        def dot(p, size, color, squash=1.):
            cv2.ellipse(patch, tuple(int(v) for v in p), (max(1, int(size)), max(1, int(size * squash))),
                        0, 0, 360, tuple(float(c) for c in color), -1, cv2.LINE_AA)
        if r == 0:
            for p in spots[np.argsort(spots[:, 1])][:int(52 * d)]:
                size = rng.uniform(6, 13)
                dot(p + [2, 3], size, base * .45)
                dot(p, size * .85, base * rng.uniform(.8, 1.5))
        elif r == 1:
            for p in spots[:int(16 * d)]:
                size = rng.uniform(9, 26)
                dot(p + [3, 4], size, base * .6, .6)
                dot(p, size, base * rng.uniform(.85, 1.3), .55)
        elif r == 2:
            for p in spots[:int(9 * d)]:
                dot(p + [2, 3], 6, base * .6, .8)
                dot(p, 6, (225, 235, 235), .75)
                dot(p + [5, -1], 2.4, (60, 60, 60))
        elif r == 3:
            direction = np.array([np.cos(angle), np.sin(angle)])
            for k in np.arange(-80, 80, 9 / d):
                q = np.array([w / 2, h / 2]) + k * 1.6 * np.array([-direction[1], direction[0]])
                a, b = (q - 200 * direction).astype(int), (q + 200 * direction).astype(int)
                cv2.line(patch, tuple(map(int, a)), tuple(map(int, b)),
                         tuple(float(c) for c in base * rng.uniform(.68, .85)), 2, cv2.LINE_AA)
        elif r == 4:
            for p in spots[np.argsort(spots[:, 1])][:int(17 * d)]:
                size = rng.uniform(14, 36)
                peak = np.array([p, p + [-size * .7, size], p + [size * .1, size]]).astype(np.int32)
                cv2.fillPoly(patch, [peak], tuple(float(c) for c in base * rng.uniform(1., 1.4)), cv2.LINE_AA)
                cv2.fillPoly(patch, [np.array([p, p + [size * .1, size], p + [size * .75, size]]).astype(np.int32)],
                             tuple(float(c) for c in base * rng.uniform(.5, .75)), cv2.LINE_AA)
        else:
            for p in spots[:int(12 * d)]:
                cv2.ellipse(patch, tuple(map(int, p)), (int(rng.uniform(14, 34)), 5), 0, 180, 360,
                            tuple(float(c) for c in base * .85), 2, cv2.LINE_AA)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [outline - [x, y]], 255, cv2.LINE_AA)
    alpha = mask[..., None] / 255.
    area = canvas[y:y + h, x:x + w]
    area[:] = (area * (1 - alpha) + patch.clip(0, 255) * alpha).astype(np.uint8)


def _board(rng: np.random.Generator, scene: Scene, style: Style) -> tuple[np.ndarray, np.ndarray]:
    """The flat parts from above, and their outline."""
    side = int(2 * HALF * TEX)
    canvas = np.full((side, side, 3), style.sea, np.uint8)
    canvas = (canvas * (1 + .3 * (_noise(rng, (side, side), 40) - .5))[..., None]).clip(0, 255).astype(np.uint8)
    rim = rng.uniform(5.35, 5.95)
    corners = np.array([[np.cos(a), np.sin(a)] for a in np.arange(6) * np.pi / 3]) * rim
    outline = np.zeros((side, side), np.uint8)
    cv2.fillPoly(outline, [((corners + HALF) * TEX).round().astype(np.int32)], 255)
    sand = _shade(style.land[5], rng.uniform(.8, 1.1))
    for t in range(19):
        hexagon = np.array([[np.sin(a), -np.cos(a)] for a in np.arange(6) * np.pi / 3])
        cv2.fillPoly(canvas, [((TILES[t] + hexagon * 1.03 + HALF) * TEX).round().astype(np.int32)], sand)
    for t, r in enumerate(scene.resources):
        _land(rng, canvas, 5 if r < 0 else r, style, TILES[t])
    for k, port in enumerate(scene.harbors):
        if port < 0:
            continue
        u, v = (VERTICES[x] for x in EDGE_VERTICES[COAST[k]])
        at = HARBORS[k] + rng.normal(0, .03, 2)
        for end in (u, v):
            a, b = ((end * .97 + at * .03 + HALF) * TEX).astype(int), ((at + HALF) * TEX).astype(int)
            cv2.line(canvas, tuple(map(int, a)), tuple(map(int, b)), _shade((70, 110, 160), rng.uniform(.6, 1.3)), 7, cv2.LINE_AA)
        color = (225, 235, 240) if port == 5 else style.land[port]
        center = tuple(map(int, (at + HALF) * TEX))
        cv2.circle(canvas, center, int(.33 * TEX), _shade(color, .55), -1, cv2.LINE_AA)
        cv2.circle(canvas, center, int(.29 * TEX), color, -1, cv2.LINE_AA)
        angle = np.degrees(EDGE_ANGLES[COAST[k]]) + (180 if rng.random() < .5 else 0)
        ink = (30, 30, 30) if sum(color) > 330 else (240, 240, 240)
        if port == 5:
            _text(canvas, "3:1" if rng.random() < .7 else "?", np.array(center), .22 * TEX, angle, ink, style.font)
        else:
            _text(canvas, "2:1", np.array(center), .16 * TEX, angle, ink, style.font)
    facing = rng.integers(6) * 60. + rng.normal(0, 4)
    for t, n in enumerate(scene.numbers):
        if not n:
            continue
        away = rng.normal(0, .05, 2)
        if t == scene.robber and rng.random() < .3:
            away = away + rng.normal(0, .12, 2)
        at = (TILES[t] + away + HALF) * TEX
        radius = style.radius * TEX
        center = tuple(map(int, at))
        cv2.circle(canvas, (center[0] + 3, center[1] + 4), int(radius), _shade(style.land[max(0, scene.resources[t])], .45), -1, cv2.LINE_AA)
        cv2.circle(canvas, center, int(radius), style.token, -1, cv2.LINE_AA)
        cv2.circle(canvas, center, int(radius), _shade(style.token, .75), 2, cv2.LINE_AA)
        ink = _paint(rng, ((-4, 4), (190, 240), (150, 210))) if n in (6, 8) else (35, 30, 30)
        angle = facing + rng.normal(0, 8) if style.upright else rng.uniform(0, 360)
        up = np.array([np.sin(np.radians(angle)), -np.cos(np.radians(angle))])
        side_ = np.array([-up[1], up[0]])
        _text(canvas, str(n), at + up * radius * (.2 if style.pips else 0), radius * (.85 if style.pips else 1.05), angle, ink, style.font)
        if style.pips:
            count = 6 - abs(7 - n)
            for i in range(count):
                p = at - up * radius * .56 + side_ * (i - (count - 1) / 2) * radius * .25
                cv2.circle(canvas, tuple(map(int, p.round())), max(2, int(radius * .085)), ink, -1, cv2.LINE_AA)
    return canvas, outline


class Camera:
    def __init__(self, rng: np.random.Generator, size: tuple[int, int], steep: float | None = None):
        w, h = size
        tilt = np.radians(rng.uniform(36, 88) if steep is None else steep)
        yaw = rng.uniform(0, 2 * np.pi)
        focal = rng.uniform(.8, 1.5) * max(w, h)
        fill = rng.uniform(.72, 1.12)
        self.k = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1.]])
        distance = 11 * focal / (min(w, h) * fill)
        eye = distance * np.array([np.cos(tilt) * np.cos(yaw), np.cos(tilt) * np.sin(yaw), np.sin(tilt)])
        target = np.array([*rng.normal(0, .35, 2), 0])
        forward = (target - eye) / np.linalg.norm(target - eye)
        # The board's y axis points down on screen, which mirrors a right-handed world. Build the frame accordingly.
        right = np.cross([0, 0, 1.], forward)
        right /= np.linalg.norm(right)
        down = np.cross(right, forward)
        down = -down if np.dot(down, [0, 0, 1.]) > 0 else down
        roll = np.radians(rng.normal(0, 5))
        right, down = (np.cos(roll) * right + np.sin(roll) * down, -np.sin(roll) * right + np.cos(roll) * down)
        self.r = np.stack([right, down, forward])
        self.t = -self.r @ eye
        self.eye = eye

    def __call__(self, points: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(points) @ self.r.T + self.t
        p = p @ self.k.T
        return p[:, :2] / p[:, 2:]

    def plane(self) -> np.ndarray:
        """Homography from the table top to pixels."""
        return self.k @ np.c_[self.r[:, 0], self.r[:, 1], self.t]


def _solid(image, camera: Camera, base: np.ndarray, faces: list[np.ndarray], color, light: np.ndarray, gloss: float) -> None:
    """Draw the visible faces of a convex solid."""
    middle = np.concatenate(faces).mean(0)
    visible = []
    for face in faces:
        normal = np.cross(face[1] - face[0], face[2] - face[0])
        normal /= np.linalg.norm(normal) + 1e-9
        if np.dot(normal, face.mean(0) - middle) < 0:
            normal = -normal
        if np.dot(normal, camera.eye - face.mean(0)) > 0:
            visible.append((face, .5 + .62 * max(0, float(np.dot(normal, light))) + gloss * max(0, normal[2])))
    for face, bright in visible:
        cv2.fillConvexPoly(image, (camera(face) * 16).round().astype(np.int32), _shade(color, bright), cv2.LINE_AA, 4)


def _prism(profile: np.ndarray, depth: float, angle: float, at: np.ndarray) -> list[np.ndarray]:
    """Extrude a side view (along x, up z) and turn it on the table."""
    c, s = np.cos(angle), np.sin(angle)
    def place(x, y, z):
        return np.array([at[0] + c * x - s * y, at[1] + s * x + c * y, z])
    front = np.array([place(x, -depth / 2, z) for x, z in profile])
    back = np.array([place(x, depth / 2, z) for x, z in profile])
    sides = [np.array([front[i], front[(i + 1) % len(profile)], back[(i + 1) % len(profile)], back[i]])
             for i in range(len(profile))]
    return [front, back, *sides]


def _shadow(layer: np.ndarray, camera: Camera, faces: list[np.ndarray], light: np.ndarray) -> None:
    points = np.concatenate(faces)
    ground = points[:, :2] - points[:, 2:] * light[:2] / max(.35, light[2])
    hull = cv2.convexHull(camera(np.c_[ground, np.zeros(len(ground))]).astype(np.float32))
    cv2.fillConvexPoly(layer, (hull * 16).round().astype(np.int32), 255, cv2.LINE_AA, 4)


PIPS = {1: [(0, 0)], 2: [(-1, -1), (1, 1)], 3: [(-1, -1), (0, 0), (1, 1)], 4: [(-1, -1), (1, 1), (-1, 1), (1, -1)],
        5: [(-1, -1), (1, 1), (-1, 1), (1, -1), (0, 0)], 6: [(-1, -1), (1, 1), (-1, 1), (1, -1), (-1, 0), (1, 0)]}


def _die(image, camera: Camera, at: np.ndarray, size: float, angle: float, value: int, color, light, rng) -> None:
    profile = np.array([(-size / 2, 0), (size / 2, 0), (size / 2, size), (-size / 2, size)])
    faces = _prism(profile, size, angle, at)
    _solid(image, camera, at, faces, color, light, .1)
    ink = (30, 30, 30) if sum(color) > 380 else (245, 245, 245)
    sides = [v for v in range(1, 7) if v not in (value, 7 - value)]
    rng.shuffle(sides)
    shown = [(faces[0], sides[0]), (faces[1], 7 - sides[0]), (faces[4], value), (faces[3], sides[1]), (faces[5], 7 - sides[1])]
    middle = np.concatenate(faces).mean(0)
    for face, n in shown:
        center = face.mean(0)
        normal = (center - middle) / np.linalg.norm(center - middle)
        if np.dot(normal, camera.eye - center) <= 0:
            continue
        a, b = (face[1] - face[0]) / size, (face[3] - face[0]) / size
        for x, y in PIPS[n]:
            p = center + (a * x + b * y) * size * .26
            ring = np.array([p + (a * np.cos(k) + b * np.sin(k)) * size * .095 for k in np.arange(8) * np.pi / 4])
            cv2.fillConvexPoly(image, (camera(ring) * 16).round().astype(np.int32), ink, cv2.LINE_AA, 4)


def _tabletop(rng: np.random.Generator, size: tuple[int, int], heldout: bool) -> np.ndarray:
    w, h = size
    kind = rng.integers(3)
    if kind == 0 or heldout and kind == 1:  # Boards of wood.
        base = np.array(hsv(rng.uniform(8, 20), rng.uniform(60, 170), rng.uniform(60, 215)), np.float32)
        grain = cv2.resize(rng.random((h // 3, 4), np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        return (base * (1 + .35 * (grain - .5) + .15 * (_noise(rng, (h, w), 60) - .5))[..., None]).clip(0, 255)
    base = np.array(hsv(rng.uniform(0, 180), rng.uniform(0, 150 if heldout else 90), rng.uniform(35, 235)), np.float32)
    cloth = 1 + .12 * (_noise(rng, (h, w), 80) - .5) + (.12 * (_noise(rng, (h, w), 3) - .5) if kind == 2 else 0)
    return (base * cloth[..., None]).clip(0, 255)


def _hand(rng: np.random.Generator, image: np.ndarray, mask: np.ndarray, target: np.ndarray, unit: float) -> None:
    """An arm that reaches in from the picture's edge."""
    h, w = image.shape[:2]
    angle = rng.uniform(0, 2 * np.pi)
    away = np.array([np.cos(angle), np.sin(angle)])
    skin = hsv(rng.uniform(5, 16), rng.uniform(60, 150), rng.uniform(70, 235))
    sleeve = hsv(rng.uniform(0, 180), rng.uniform(0, 200), rng.uniform(30, 220))
    own = np.zeros((h, w), np.uint8)
    end = target + away * max(h, w) * 1.3
    wrist = target + away * unit * 1.9
    cv2.line(own, tuple(map(int, wrist)), tuple(map(int, end)), 255, int(unit * 1.0), cv2.LINE_AA)
    cloth = own.copy()
    cv2.ellipse(own, tuple(map(int, target + away * unit)), (int(unit * .95), int(unit * .7)), np.degrees(angle), 0, 360, 255, -1)
    for spread in np.linspace(-.7, .7, 4) + rng.normal(0, .08, 4):
        c, s = np.cos(angle + np.pi + spread), np.sin(angle + np.pi + spread)
        tip = target + away * unit * .9 + np.array([c, s]) * unit * rng.uniform(1.1, 1.6)
        cv2.line(own, tuple(map(int, target + away * unit * .8)), tuple(map(int, tip)), 255, max(3, int(unit * .3)), cv2.LINE_AA)
    shade = 1 + .5 * (_noise(rng, (h, w), max(8, int(unit))) - .5)
    alpha = cv2.GaussianBlur(own, (3, 3), 0)[..., None] / 255.
    tone = np.where((cloth > 0)[..., None] & (rng.random() < .7), np.array(sleeve), np.array(skin)) * shade[..., None]
    image[:] = (image * (1 - alpha) + tone.clip(0, 255) * alpha).astype(np.uint8)
    mask |= own


def render(scene: Scene, rng: np.random.Generator, *, style: Style | None = None, size: tuple[int, int] | None = None,
           hands: int | None = None, camera: Camera | None = None, clean: bool = False,
           film: int | None = None, throw: int | None = None) -> Photo:
    """One photo. Calls that share ``film`` show the same table, so only the scene, hands and sensor noise differ.

    The dice land elsewhere each time, unless ``throw`` names a throw.
    """
    seed = int(rng.integers(1 << 62)) if film is None else film

    def part(*key: int) -> np.random.Generator:
        return np.random.default_rng([seed, *key])

    moment = rng
    style = style or Style(rng)
    size = size or ((1200, 900) if rng.random() < .7 else (900, 1200))
    camera = camera or Camera(rng, size)
    w, h = size
    rng = part(0)
    image = _tabletop(rng, size, style.heldout)
    # Loose cards and other clutter on the table, below the board.
    for _ in range(int(rng.integers(0, 9))):
        a, r = rng.uniform(0, 2 * np.pi), rng.uniform(6.4, 9.5)
        at, turn = np.array([np.cos(a), np.sin(a)]) * r, rng.uniform(0, np.pi)
        half = np.array([[-.6, -.95], [.6, -.95], [.6, .95], [-.6, .95]]) @ np.array(
            [[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
        corners = camera(np.c_[at + half, np.zeros(4)])
        if np.abs(corners).max() < 5000:
            cv2.fillConvexPoly(image, corners.round().astype(np.int32), _paint(rng, ((0, 180), (20, 200), (90, 240))), cv2.LINE_AA)
    flat, outline = _board(part(1), scene, style)
    plane = camera.plane()
    lift = plane @ np.array([[1 / TEX, 0, -HALF], [0, 1 / TEX, -HALF], [0, 0, 1.]])
    warped = cv2.warpPerspective(flat, lift, size, flags=cv2.INTER_AREA)
    alpha = cv2.warpPerspective(outline, lift, size, flags=cv2.INTER_LINEAR)[..., None] / 255.
    image = (image * (1 - alpha) + warped * alpha).astype(np.uint8)

    rng = part(2)
    a, up = rng.uniform(0, 2 * np.pi), rng.uniform(.55, .95)
    light = np.array([np.cos(a) * (1 - up ** 2) ** .5, np.sin(a) * (1 - up ** 2) ** .5, up])
    things: list[tuple[float, object]] = []
    shadows = np.zeros((h, w), np.uint8)
    gloss = rng.uniform(0, .2)

    def put(faces, color):
        _shadow(shadows, camera, faces, light)
        depth = -np.linalg.norm(np.concatenate(faces).mean(0) - camera.eye)
        things.append((depth, lambda: _solid(image, camera, None, faces, color, light, gloss)))

    k = style.size
    for e, owner in enumerate(scene.roads):
        if owner >= 0:
            rng = part(3, e)
            half, tall = .29 * k * rng.uniform(.92, 1.08), .11 * k
            box = np.array([(-half, 0), (half, 0), (half, tall), (-half, tall)])
            put(_prism(box, .12 * k, EDGE_ANGLES[e] + rng.normal(0, .06), EDGES[e] + rng.normal(0, .03, 2)), style.paint[COLORS[owner]])
    for v, owner in enumerate(scene.owners):
        if owner < 0:
            continue
        rng = part(4, v)
        at, turn, color = VERTICES[v] + rng.normal(0, .035, 2), rng.uniform(0, np.pi), style.paint[COLORS[owner]]
        if scene.buildings[v] == 1:
            x, wall, top = .15 * k, .17 * k, .3 * k
            put(_prism(np.array([(-x, 0), (x, 0), (x, wall), (0, top), (-x, wall)]), .22 * k, turn, at), color)
        else:
            x, low, wall, top = .24 * k, .2 * k, .32 * k, .46 * k
            c, s = np.cos(turn), np.sin(turn)
            # Two convex parts: a tower with a roof and a lower hall.
            tower, hall = at + np.array([c, s]) * -.11 * k, at + np.array([c, s]) * .12 * k
            half = .12 * k
            put(_prism(np.array([(-half, 0), (half, 0), (half, low), (-half, low)]), .24 * k, turn, hall), color)
            put(_prism(np.array([(-half, 0), (half, 0), (half, wall), (0, top), (-half, wall)]), .24 * k, turn, tower), color)

    rng = part(5, scene.robber)

    def pawn(at):
        tall = rng.uniform(.5, .75)
        profile = [(0, .2), (.12, .19), (.3, .13), (.55, .15), (.68, .1), (.74, .15), (.88, .15), (1, .05)]
        def draw():
            for z, radius in [(np.interp(q, [p[0] for p in profile], [p[1] for p in profile]), q) for q in np.linspace(0, 1, 26)]:
                ring = np.array([[at[0] + z * np.cos(b), at[1] + z * np.sin(b), radius * tall] for b in np.arange(16) * np.pi / 8])
                cv2.fillConvexPoly(image, (camera(ring) * 16).round().astype(np.int32),
                                   _shade(style.robber, .65 + .5 * radius), cv2.LINE_AA, 4)
        things.append((-np.linalg.norm(np.array([*at, .3]) - camera.eye), draw))
        _shadow(shadows, camera, _prism(np.array([(-.15, 0), (.15, 0), (.12, tall), (-.12, tall)]), .3, 0, at), light)

    spot = TILES[scene.robber] + (rng.normal(0, .1, 2) if rng.random() < .5 else
                                  rng.uniform(.3, .5) * np.array([np.cos(b := rng.uniform(0, 6.3)), np.sin(b)]))
    pawn(spot)
    dice = []
    rng = toss = moment if throw is None else part(8, throw)
    tint = rng.permutation(len(style.die))
    cluster = None
    for i, value in enumerate(scene.dice):
        for _ in range(40):
            if cluster is None:
                a, r = rng.uniform(0, 2 * np.pi), rng.uniform(4.9, 7.6)
                at = np.array([np.cos(a), np.sin(a)]) * r
            else:
                at = cluster + rng.normal(0, .8, 2)
            pixel = camera(np.array([[*at, .19]]))[0]
            if (30 < pixel[0] < w - 30 and 30 < pixel[1] < h - 30 and np.linalg.norm(at) > 4.6
                    and all(np.linalg.norm(at - d[1]) > .6 for d in dice)):
                break
        else:
            continue
        cluster = at
        size_ = rng.uniform(.32, .42)
        color, turn = style.die[tint[i % 2 if rng.random() < .6 else 0]], rng.uniform(0, np.pi)
        profile = np.array([(-size_ / 2, 0), (size_ / 2, 0), (size_ / 2, size_), (-size_ / 2, size_)])
        _shadow(shadows, camera, _prism(profile, size_, turn, at), light)
        things.append((-np.linalg.norm(np.array([*at, .2]) - camera.eye),
                       lambda at=at, size_=size_, turn=turn, value=value, color=color:
                       _die(image, camera, at, size_, turn, value, color, light, toss)))
        middle = camera(np.array([[*at, size_ / 2]]))[0]
        width = np.linalg.norm(camera(np.array([[*at, 0], [*at, size_]])) - camera(np.array([[at[0] + size_, at[1], 0], [at[0], at[1] + size_, size_]])), axis=1).max()
        dice.append(((float(middle[0]), float(middle[1]), float(width), value), at))
    soft = cv2.GaussianBlur(shadows, (0, 0), part(6).uniform(1, 5)).astype(np.float32) / 255
    image = (image * (1 - part(7).uniform(.25, .6) * soft)[..., None]).astype(np.uint8)
    for _, draw in sorted(things, key=lambda x: x[0]):
        draw()

    covered = np.zeros((h, w), np.uint8)
    unit = float(np.linalg.norm(np.subtract(*camera(np.array([[0, 0, 0], [1, 0, 0.]])))))
    count = hands if hands is not None else int(rng.choice(3, p=[.6, .3, .1]))
    for _ in range(count):
        _hand(rng, image, covered, camera(np.array([[*rng.uniform(-4.5, 4.5, 2), 0]]))[0], unit * rng.uniform(.8, 1.2))
    return Photo(image if clean else _expose(part(8), image, style.heldout, moment), plane, scene, [d[0] for d in dice], covered)


def _expose(rng: np.random.Generator, image: np.ndarray, heldout: bool, sensor: np.random.Generator) -> np.ndarray:
    """Room light, lens and sensor."""
    h, w = image.shape[:2]
    x = image.astype(np.float32) / 255
    a = rng.uniform(0, 2 * np.pi)
    ramp = (np.linspace(-1, 1, w)[None] * np.cos(a) + np.linspace(-1, 1, h)[:, None] * np.sin(a)).astype(np.float32)
    x *= (1 + rng.uniform(0, .38) * ramp)[..., None]
    if rng.random() < .35:  # The edge of a shadow across the table.
        x *= (1 - rng.uniform(.15, .45) * (1 / (1 + np.exp(-(ramp - rng.uniform(-.5, .5)) * rng.uniform(5, 40)))))[..., None]
    warm = rng.uniform(-.17, .17) * (1.25 if heldout else 1)
    x *= np.array([1 - warm, 1 + rng.uniform(-.04, .04), 1 + warm], np.float32)
    if rng.random() < .3:  # A lamp's reflection.
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cy, cx, r = rng.uniform(0, h), rng.uniform(0, w), rng.uniform(.05, .2) * w
        x += (rng.uniform(.2, .6) * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r)))[..., None]
    x = (x * rng.uniform(.62, 1.22)).clip(0, 1) ** rng.uniform(.8, 1.25)
    if rng.random() < .5:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(.4, 1.5))
    if rng.random() < .15:
        n = int(rng.integers(3, 8))
        kernel = np.zeros((n, n), np.float32)
        kernel[n // 2] = 1 / n
        kernel = cv2.warpAffine(kernel, cv2.getRotationMatrix2D((n / 2 - .5, n / 2 - .5), rng.uniform(0, 180), 1), (n, n))
        x = cv2.filter2D(x, -1, kernel / kernel.sum())
    x += sensor.normal(0, rng.uniform(.003, .03), x.shape).astype(np.float32)
    out = (x.clip(0, 1) * 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 96))])[1], 1)


def make(seed: int, heldout: bool = False) -> Photo:
    rng = np.random.default_rng([seed, int(heldout)])
    return render(random_scene(rng), rng, style=Style(rng, heldout))


def flat_view(photo: Photo) -> np.ndarray:
    """The straightened board, straight from the true camera."""
    from .geometry import FLAT, SIZE
    return cv2.warpPerspective(photo.image, FLAT @ np.linalg.inv(photo.homography), (SIZE, SIZE), flags=cv2.INTER_AREA)


__all__ = ["COLORS", "Camera", "Photo", "Scene", "Style", "flat_view", "make", "project", "random_scene", "render"]
