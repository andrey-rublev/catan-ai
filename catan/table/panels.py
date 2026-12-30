"""Read the panels beside a drawn board: the bank, every player's counts, whose turn it is, and the viewer's own cards.

Everything is measured from the purple development cards, because each player's panel and the bank show one.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .screen import _patch, blobs

PURPLE = (125, 88, 185)
BADGE = (36, 92, 188)
AVATAR = dict(red=(232, 55, 58), blue=(50, 110, 195), green=(50, 200, 35), orange=(248, 150, 30), black=(75, 75, 78),
              white=(225, 225, 225), purple=(140, 65, 190))
CARDS = ((45, 200, 30), (200, 95, 80), (125, 212, 5), (225, 148, 45), (125, 175, 155))  # Wood, brick, sheep, wheat, ore.
# The figures 0 to 9 of a common sans serif, bold and then regular: width by height, then 12 rows of 8 shades.
DIGITS = (
    (0.706, "016997200799998139921995697006978960059889500599895005998960059879700797499219941899998002799610"),
    (0.430, "000258993579999999999999774399990001999900019999000199990001999900019999000199990001999900019999"),
    (0.660, "157998404999999546323898000006990000189800006994002799500389840028982000699422228999999999999999"),
    (0.618, "379997205999998232005995000039950123798106999720057899820000499700000899510049979999998268998620"),
    (0.765, "000069700002997000069970002989700079597004953970397039708964698499999999555579850000397000003970"),
    (0.630, "399999944999999449822221597000005985530069999971344589960000199800000898521159969999998168998510"),
    (0.686, "002799820399999218961011498100007963662089899993899438978960059979600499498217971799998201699720"),
    (0.704, "999999999999999822222895000049810001895000049920000796000029930000598000008960000299500003993000"),
    (0.696, "027997201899898259811895597006952894498103999930289779827960079699400498896007973998899303799730"),
    (0.686, "027996102899997179712894995006979950069879834999289998980256459700000795120159923999994028997300"),
    (0.637, "016997200773278149100185670000678500005985000049850000498500005876000067491001841873277102799610"),
    (0.350, "000025892458999989753699100006990000069900000699000006990000069900000699000006990000069900000699"),
    (0.610, "158997204732378120000294000001950000039300001770000287100058500006830000581000008622222299999999"),
    (0.569, "278996204422388100000394000003940000177104678610024468610000029600000068000001877422378268998620"),
    (0.714, "000019500000695000028850000747500048075001830750175007506711175199999999222227620000075000000750"),
    (0.560, "399999933942222149100000590000006933200068889840000016940000008800000078000002966322488178998510"),
    (0.618, "002799820296223118500000491000007713430087777971993002868700006977000059581000771773269201699720"),
    (0.643, "999999992222238600000481000018500000481000008500000491000007600000294000004910000067000000860000"),
    (0.627, "027997201872278149100194491001941861168102999920286225927700007795000059870000783962369303799730"),
    (0.618, "027997202862378177000185950000678600006969200299179778780045416700000085000004922422594028997300"),
)
SHAPES = np.array([[int(c) for c in cells] for _, cells in DIGITS], float).reshape(-1, 12, 8) / 9
WIDTHS = np.array([w for w, _ in DIGITS])


@dataclass
class Seat:
    color: str | None
    cards: int | None
    dev_cards: int | None
    knights: int | None
    playing: bool


@dataclass
class Panels:
    seats: list[Seat]  # From top to bottom. The viewer is the last one, and play goes in this order.
    bank: list[int | None]  # Five resources, then development cards.
    hand: list[int | None] = field(default_factory=lambda: [0] * 5)
    strange: int = 0  # Development cards in the viewer's row.


def _shape(ink: np.ndarray, box: tuple[int, ...]) -> np.ndarray:
    """The figure in a box, resampled to 12 x 8 cells."""
    x0, y0, x1, y1 = box[0], box[1], box[2] + 1, box[3] + 1
    ys, xs = y0 + (np.arange(48) + .5) * (y1 - y0) / 48 - .5, x0 + (np.arange(32) + .5) * (x1 - x0) / 32 - .5
    yi = np.clip(np.floor(ys).astype(int), 0, ink.shape[0] - 2)
    xi = np.clip(np.floor(xs).astype(int), 0, ink.shape[1] - 2)
    fy, fx = np.clip(ys - yi, 0, 1)[:, None], np.clip(xs - xi, 0, 1)[None]
    full = (ink[yi][:, xi] * (1 - fy) * (1 - fx) + ink[yi + 1][:, xi] * fy * (1 - fx)
            + ink[yi][:, xi + 1] * (1 - fy) * fx + ink[yi + 1][:, xi + 1] * fy * fx)
    return full.reshape(12, 4, 8, 4).mean((1, 3))


def _figures(ink: np.ndarray, level: float) -> list[tuple[int, ...]]:
    """Boxes that may each hold one figure."""
    h, w = ink.shape
    found: list[tuple[int, ...]] = []
    for x0, y0, x1, y1, _ in blobs(ink > level):
        tall, wide = y1 - y0 + 1, x1 - x0 + 1
        if not .33 * h <= tall <= .85 * h or y0 < 2:
            continue
        if wide > .95 * tall:  # Two figures that touch: cut where the ink is thinnest.
            a, b = x0 + round(.3 * wide), x1 - round(.25 * wide)
            cut = a + int(ink[y0:y1 + 1, a:b + 1].sum(0).argmin())
            found += [(x0, y0, cut - 1, y1), (cut + 1, y0, x1, y1)]
        else:
            found.append((x0, y0, x1, y1))
    return sorted(found)


def number(ink: np.ndarray) -> int | None:
    """The number written in a small area, given how much ink (0 to 1) is on each pixel."""
    if min(ink.shape) < 6 or ink.max() < .3:
        return None
    ink = np.pad(np.clip(ink / min(1., ink.max()), 0, 1), 1)  # Thin figures are paler.
    best, answer = .3, None
    for level in (.35, .45, .55, .65, .75):
        figures = _figures(ink, level)
        if not 1 <= len(figures) <= 2 or min(f[2] - f[0] for f in figures) < 1:
            continue
        scores = []
        for box in figures:
            width = (box[2] - box[0] + 1) / (box[3] - box[1] + 1)
            scores.append(np.abs(SHAPES - _shape(ink, box)).mean((1, 2)) + .35 * np.abs(WIDTHS - width))
        worst = max(float(s.min()) for s in scores) + .6 * max(0., level - .5)  # High levels lose thin strokes.
        value = int("".join(str(int(s.argmin()) % 10) for s in scores))
        if worst < best and value <= 25:  # There are never more cards of a kind.
            best, answer = worst, value
    return answer


def _badge(image: np.ndarray, right: float, top: float, w: float) -> int | None:
    """White figures on the blue corner of a card."""
    x0, x1, y0, y1 = round(right - .72 * w), round(right) + 1, round(top) - 1, round(top + .52 * w)
    part = image[max(0, y0):y1, max(0, x0):x1].astype(float)
    if not part.size:
        return None
    # The blue corner itself says where the figures can be.
    blue = _close(part, BADGE, 45)
    columns, rows = np.flatnonzero(blue.sum(0) >= 2), np.flatnonzero(blue.sum(1) >= 2)
    if len(columns) < 6 or len(rows) < 6:
        return None
    part = part[rows[0]:rows[-1] + 1, max(0, columns[0] - round(.1 * w)):columns[-1] + 1]
    # Ink runs from the corner's blue to white. Any other color is the card behind it.
    way = 255. - np.array(BADGE)
    ink = (part - BADGE) @ way / (way @ way)
    off = np.linalg.norm(part - BADGE - ink[..., None] * way, axis=2)
    return number(np.where(off < 40, ink, 0))


def _close(image: np.ndarray, color: tuple[int, ...], within: float) -> np.ndarray:
    return ((image.astype(np.int32) - color) ** 2).sum(2) < within ** 2


def read(image: np.ndarray, left: float) -> Panels | None:
    """The panels to the right of ``left``, which is the middle of the board."""
    start = max(0, int(left))
    cards = []
    for x0, y0, x1, y1, size in blobs(_close(image[:, start:], PURPLE, 48)):
        w, h = x1 - x0 + 1, y1 - y0 + 1
        if w >= 18 and 1.25 < h / w < 1.85 and size > .15 * w * h:
            cards.append((y1, x0 + start, x1 + start, w))
    if len(cards) < 3:
        return None
    cards.sort()
    w = float(np.median([c[3] for c in cards]))
    height = 1.48 * w  # Of a single card inside its rim.
    bottom, _, right, small = cards[0]  # The bank's cards are a little smaller, and its piles stick out at the top.
    bank = _bank(image, right, bottom, small)
    seats = []
    for bottom, x0, x1, _ in cards[1:]:
        top = bottom - height
        votes = {name: 0. for name in AVATAR}
        for name, color in AVATAR.items():
            for dy in (.3, .9):  # The viewer's circle is larger and sits higher.
                ring = np.concatenate([_patch(image, x0 + a * w, top + dy * w, .05 * w, .05 * w)
                                       for a in (-3.52, -3.45, -2.85, -2.78)])
                votes[name] += float((np.linalg.norm(ring - color, axis=1) < 50).mean()) if len(ring) else 0.
        if max(v for name, v in votes.items() if name != "white") > .5:
            votes["white"] = 0.  # The circle has a white rim.
        ground = np.median(_patch(image, x0 + 1.25 * w, top + .2 * w, .05 * w, .1 * w), 0)
        tiny = image[max(0, round(top + .95 * w)):round(top + 1.7 * w), round(x0 + 1.65 * w):round(x0 + 2.35 * w)].astype(float).max(2)
        shade = np.median(tiny) if tiny.size else 0
        seats.append(Seat(max(votes, key=votes.get) if max(votes.values()) > .3 else None,
                          _badge(image, x1 - 1.31 * w, top, w), _badge(image, x1, top, w),
                          number((shade - tiny) / max(30., .62 * shade)) if tiny.size else None,
                          bool(ground.min() > 200)))
    out = Panels(seats, bank)
    _hand(image, out, top, x0 - 4.5 * w, w)
    return out


def _corners(image: np.ndarray, x0: float, y0: float, x1: float, y1: float, w: float) -> list[tuple[int, int, int]]:
    """The blue corners of cards in an area: right edge, top edge and width."""
    left, top = max(0, round(x0)), max(0, round(y0))
    whole: list[list[int]] = []
    for a, b, c, d, size in sorted(blobs(_close(image[top:round(y1), left:max(left + 1, round(x1))], BADGE, 40))):
        if size < .01 * w * w:
            continue
        if whole and a <= whole[-1][2] and max(c, whole[-1][2]) - whole[-1][0] < .85 * w and (
                max(d, whole[-1][3]) - min(b, whole[-1][1]) < .85 * w):  # Figures can cut a corner in two.
            last = whole[-1]
            last[1], last[2], last[3] = min(last[1], b), max(last[2], c), max(last[3], d)
        else:
            whole.append([a, b, c, d])
    return [(left + c + 1, top + b, c - a + 1) for a, b, c, d in whole
            if .35 * w < c - a + 1 < .85 * w and .35 * w < d - b + 1 < .85 * w]


def _bank(image: np.ndarray, right: int, bottom: int, w: int) -> list[int | None]:
    corners = _corners(image, right - 8.2 * w, bottom - 1.9 * w, right + .4 * w, bottom - .3 * w, w)
    return [_badge(image, edge, top, 1.45 * size) for edge, top, size in corners] if len(corners) == 6 else [None] * 6


def _hand(image: np.ndarray, out: Panels, top: float, right: float, w: float) -> None:
    """The viewer's cards lie in one row at the height of the lowest panel's cards."""
    for edge, head, _ in _corners(image, 0, top - .35 * w, right, top + .75 * w, w):
        # Below the badge, near the card's right rim, lies its plain ground.
        ground = np.concatenate([_patch(image, edge - k * w, head + 1.3 * w, .04 * w, .04 * w) for k in (.2, .85)])
        far = np.linalg.norm(np.median(ground, 0) - np.array(CARDS, float), axis=1)
        count = _badge(image, edge, head, w)
        if far.min() < 60:
            out.hand[int(far.argmin())] = count
        elif np.linalg.norm(np.median(ground, 0) - PURPLE) < 60:
            out.strange += count or 1
