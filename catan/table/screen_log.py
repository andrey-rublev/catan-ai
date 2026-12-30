"""The newest line of the game log, if it is a trade offer.

Words are told apart by their length alone. "Blue wants to give (cards) for (cards)" has a long text, then a very short one.
"""
from __future__ import annotations

import numpy as np

from .panels import AVATAR, CARDS
from .screen import blobs

ICON = (.047, .063)  # Width and height of a card, in widths of the log.


def _runs(flags: np.ndarray, gap: int = 1) -> list[tuple[int, int]]:
    """First and last index of each stretch. Holes shorter than ``gap`` do not split one."""
    where = np.flatnonzero(flags)
    if not len(where):
        return []
    cuts = np.flatnonzero(np.diff(where) > gap)
    return list(zip(where[np.r_[0, cuts + 1]].tolist(), where[np.r_[cuts, len(where) - 1]].tolist()))


def _panel(image: np.ndarray, x: int, bottom: int) -> tuple[int, int, int, int] | None:
    """The topmost light panel above the bank: left, top, right, bottom."""
    light = image[:bottom].astype(np.int16)
    light = (light[..., 0] > 205) & (light[..., 2] > 175) & (light[..., 0] - light[..., 2] >= 2) & (light[..., 0] - light[..., 2] < 50)
    # Cards at the start of a line can hide a single column, so look at a wider strip.
    strip = light[:, max(0, x - round(.012 * image.shape[1])):x + round(.012 * image.shape[1])].any(1)
    for top, end in _runs(strip, 2):
        if end - top < 40:
            continue
        # The left edge below the rounded corner, and the right one.
        row = _runs(light[end - 5], 3)
        side = next(((a, b) for a, b in row if a <= x <= b), None)
        if side and side[1] - side[0] > 2 * 40:
            return side[0], top, side[1], end
    return None


def _color(pixels: np.ndarray, colors: list[str]) -> str | None:
    tint = np.median(pixels, 0)
    tint = tint - tint.mean()
    best, name = .9, None
    for color in colors:
        other = np.array(AVATAR[color], float) - np.mean(AVATAR[color])
        if (size := np.linalg.norm(other) * np.linalg.norm(tint)) > 100 and (score := float(tint @ other / size)) > best:
            best, name = score, color
    return name


def offer(image: np.ndarray, x: int, bottom: int, colors: list[str]) -> tuple[str, list[int], list[int]] | None:
    """Who offers, what they give and what they want. ``x`` lies near the left edge of the panels, ``bottom`` above the bank."""
    box = _panel(image, x, bottom)
    if box is None:
        return None
    left, top, right, end = box
    width = right - left + 1
    part = image[top + 3:end - 2, left + 4:left + round(.905 * width)].astype(np.int16)
    high, low = part.max(2), part.min(2)
    ink = ~((low > 165) & (high - low < 50))
    vivid = ink & (high - low > 70)
    iw, ih = ICON[0] * width, ICON[1] * width
    lines = [(a, b) for a, b in _runs(ink.any(1), 2) if b - a > .3 * ih]
    entry: list[tuple[int, int]] = []
    name = 0, 0
    for a, b in lines:
        columns = _runs(vivid[a:b + 1].any(0), round(.022 * width))
        first = next(((p, q) for p, q in columns if .10 * width < p < .16 * width and q - p > 1.2 * iw), None)
        # A new entry starts with a small figure and a name in the player's color.
        if first and ink[a:b + 1, :first[0] - 2].any():
            entry, name = [(a, b)], first
        elif entry:
            entry.append((a, b))
    if not entry or lines[-1][1] > ink.shape[0] - 3 or len(entry) > 4:
        return None
    a, b = entry[0]
    line = vivid[a:b + 1, name[0]:name[1] + 1]
    who = _color(part[a:b + 1, name[0]:name[1] + 1][line].astype(float), colors)
    texts, groups = [0.], [[0] * 5]
    for k, (a, b) in enumerate(entry):
        icons = []
        for x0, y0, x1, y1, size in blobs(ink[a:b + 1]):
            w, h = x1 - x0 + 1, y1 - y0 + 1
            if abs(w - iw) < .3 * iw and abs(h - ih) < .3 * ih and size > .7 * w * h:
                icons.append((x0, x1, a + y0, a + y1))
        dark = (ink[a:b + 1] & (high[a:b + 1] < 110)).any(0)
        if k == 0:
            dark[:name[1] + 1] = False
        for x0, x1, _, _ in icons:
            dark[x0 - 1:x1 + 2] = False
        spots = sorted([(x0, "icon", (x0, x1, y0, y1)) for x0, x1, y0, y1 in icons])
        starts = [0, *[s[2][1] + 1 for s in spots]]
        stops = [*[s[0] for s in spots], len(dark)]
        for i, (p, q) in enumerate(zip(starts, stops)):
            where = np.flatnonzero(dark[p:q])
            if len(where) > 3:
                if any(groups[-1]):
                    groups.append([0] * 5)
                    texts.append(0.)
                texts[-1] += (where[-1] - where[0] + 1) / width
            if i < len(spots):
                x0, x1, y0, y1 = spots[i][2]
                # Most of a card is its plain ground. The picture on it and the rim have other colors.
                ground = part[y0 + 1:y1, x0 + 1:x1].reshape(-1, 1, 3) - np.array(CARDS, float)
                far = np.linalg.norm(ground, axis=2)
                share = np.bincount(far.argmin(1)[far.min(1) < 60], minlength=5) / len(far)
                if share.max() < .2:
                    return None
                groups[-1][int(share.argmax())] += 1
    if who and len(groups) == 2 and all(map(any, groups)) and .28 < texts[0] < .36 and .04 < texts[1] < .09:
        return who, groups[0], groups[1]
    return None
