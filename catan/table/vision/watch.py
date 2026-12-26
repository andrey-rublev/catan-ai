"""Turn a stream of readings into table events.

A site counts as changed only after several still, uncovered looks agree. Hands and arms cover sites, and a covered site
says nothing. The rules decide later whether the change makes sense.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from catan.engine import Phase

from ..events import SURE, Event
from ..tracker import Tracker
from .geometry import VERTICES, project
from .read import COLORS, Die, Reading, look

KEEP = .75  # How much of the old evidence survives each new look.
ENOUGH = 2.2  # Evidence (about three clear looks) before a change is reported.
SEEN = .55  # Below this chance of being visible, a site is ignored.
CLEAR = .96  # A wrong roll deals wrong cards, so dice have to be clearer than pieces.
PATIENCE = 5  # Looks before a change that stays doubtful becomes a question.
AGAIN = 12  # Looks before an unsettled change is reported again.
MOVED = .25  # Dice that shifted less than this many tile sides were not rolled again.


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, .02, .98)
    return np.log(p / (1 - p))


@dataclass
class Look:
    """What one frame showed, for the screen."""

    found: bool
    still: bool = False
    fit: float = 0.
    outline: list[list[float]] | None = None  # The island's rim as fractions of the picture.
    dice: list[tuple[int, float]] = field(default_factory=list)
    covered: float = 0.  # Share of the island that is hidden.
    events: list[Event] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)  # In the log, but not on the table.


class Watcher:
    def __init__(self, colors: list[str]):
        self.colors = [COLORS.index(c) for c in colors]
        self._road = np.zeros(72)
        self._town = np.zeros((54, 2))  # Something stands here; it is a city.
        self._road_paint = np.zeros((72, len(colors)))
        self._town_paint = np.zeros((54, len(colors)))
        self._robber = np.zeros(19)
        self._small: np.ndarray | None = None
        self._dice: list[Die] = []  # Lying still since the last look.
        self._told: list[Die] | None = None  # The roll already reported.
        self._agree = 0
        self._waited: dict[tuple, int] = {}  # Looks since a change was first noticed.
        self._reported: dict[tuple, tuple[int, bool]] = {}  # Looks since a change was last reported, and whether surely.

    # ---- One frame ---------------------------------------------------------------------------------------------

    def frame(self, image: np.ndarray, tracker: Tracker) -> Look:
        """Read one frame (BGR) against the tracked game."""
        still = self.still(image)
        return self.judge(look(image), tracker, still, image.shape[:2])

    def judge(self, reading: Reading | None, tracker: Tracker, still: bool = True, size: tuple[int, int] = (1, 1)) -> Look:
        if reading is None:
            return Look(False, still)
        board = tracker.board
        reading = reading.facing(board.resources, board.numbers)
        rim = project(reading.homography, VERTICES[cv2.convexHull(VERTICES.astype(np.float32), returnPoints=False)[:, 0]])
        out = Look(True, still, round(reading.fit, 3), (rim / [size[1], size[0]]).round(4).tolist(),
                   [(d.value, round(d.confidence, 2)) for d in reading.dice], round(1 - float(reading.see_tiles.mean()), 2))
        if reading.like(board.resources, board.numbers) < -2.5:
            return out  # Another board, or a false find.
        out.events += self._roll(reading, tracker)
        if still:
            self._gather(reading)
            out.events += self._changes(tracker)
            out.missing = missing(reading, tracker)
        return out

    def still(self, image: np.ndarray) -> bool:
        """Nothing large moves, compared with the last frame."""
        small = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(image, (96, 72), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY),
                                 (5, 5), 0).astype(np.float32)
        small -= small.mean()
        before, self._small = self._small, small
        return before is not None and float((np.abs(small - before) > 14).mean()) < .03

    # ---- Dice --------------------------------------------------------------------------------------------------

    def _roll(self, reading: Reading, tracker: Tracker) -> list[Event]:
        dice = reading.dice
        if len(dice) != 2:
            self._agree = 0
            return []
        if self._same(dice, self._dice):
            self._agree += 1
        else:
            self._agree = 1
        self._dice = dice
        if self._agree < 2 or (self._told is not None and self._same(dice, self._told)):
            return []
        sure = min(d.confidence for d in dice)
        if sure < CLEAR and self._agree < PATIENCE:
            return []  # A clearer look may follow.
        first = self._told is None
        self._told = dice
        if first and tracker.state.dice_roll and tracker.state.dice_roll == dice[0].value + dice[1].value:
            return []  # The dice of the roll that is already in the log.
        a, b = sorted(d.value for d in dice)
        return [Event(kind="roll", total=a + b, dice=[a, b], source="camera", confidence=round(sure if sure >= CLEAR else min(sure, SURE - .01), 3))]

    @staticmethod
    def _same(a: list[Die], b: list[Die]) -> bool:
        if len(a) != len(b):
            return False
        for pair in (b, b[::-1]):
            if all(x.value == y.value and np.hypot(*(x.at - y.at)) < MOVED for x, y in zip(a, pair)):
                return True
        return False

    # ---- Pieces ------------------------------------------------------------------------------------------------

    def _gather(self, r: Reading) -> None:
        def add(old: np.ndarray, new: np.ndarray, seen: np.ndarray) -> None:
            keep = seen > SEEN
            old[keep] = KEEP * old[keep] + (new * np.clip(seen, 0, 1).reshape(-1, *[1] * (new.ndim - 1)))[keep]

        add(self._road, logit(r.road), r.see_edges)
        add(self._town, np.stack([logit(1 - r.building[:, 0]),
                                  logit(r.building[:, 2] / (r.building[:, 1] + r.building[:, 2] + 1e-6))], 1), r.see_vertices)
        add(self._road_paint, np.log(r.paint[:, self.colors] + .01), r.see_edges)
        add(self._town_paint, np.log(r.owner[:, self.colors] + .01), r.see_vertices)
        add(self._robber, logit(r.robber), r.see_tiles)

    def _changes(self, tracker: Tracker) -> list[Event]:
        s = tracker.state
        found: list[tuple[tuple, Event]] = []

        def sure(evidence: float) -> float:
            return float(1 / (1 + np.exp(-evidence / 1.6)))

        def player(paint: np.ndarray) -> tuple[int, float]:
            p = np.exp((paint - paint.max()) / 2)
            p /= p.sum()
            return int(p.argmax()), float(p.max())

        for v in np.flatnonzero(self._town[:, 0] > ENOUGH):
            seat, share = player(self._town_paint[v])
            if s.buildings[v] == 0:
                found.append((("settlement", v), Event(kind="settlement", seat=seat, site=int(v), source="camera",
                                                       confidence=round(sure(self._town[v, 0]) * share, 3))))
            elif s.buildings[v] == 1 and self._town[v, 1] > ENOUGH:
                found.append((("city", v), Event(kind="city", seat=s.owners[v], site=int(v), source="camera",
                                                 confidence=round(sure(self._town[v, 1]), 3))))
        for e in np.flatnonzero(self._road > ENOUGH):
            if s.roads[e] < 0:
                seat, share = player(self._road_paint[e])
                found.append((("road", e), Event(kind="road", seat=seat, site=int(e), source="camera",
                                                 confidence=round(sure(self._road[e]) * share, 3))))
        tile = int(self._robber.argmax())
        if tile != s.robber and self._robber[tile] > ENOUGH and self._robber[s.robber] < 0:
            found.append((("robber", tile), Event(kind="robber", tile=tile, source="camera",
                                                  confidence=round(sure(self._robber[tile]), 3))))
        # Wait until a change is clear enough to record. One that stays doubtful becomes a question.
        news = []
        self._waited = {key: self._waited.get(key, 0) + 1 for key, _ in found}
        self._reported = {k: (n + 1, clear) for k, (n, clear) in self._reported.items() if n < AGAIN}
        for key, event in found:
            clear = event.confidence >= SURE
            told = self._reported.get(key)
            if (clear and not (told and told[1])) or (told is None and self._waited[key] >= PATIENCE):
                self._reported[key] = 0, clear
                news.append(event)
        return self._order(news, s.phase)

    @staticmethod
    def _order(events: list[Event], phase: Phase) -> list[Event]:
        rank = {"robber": 0, "settlement": 2, "city": 3, "road": 1}
        if phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
            rank["road"] = 4
        return sorted(events, key=lambda e: rank[e.kind])


def missing(reading: Reading, tracker: Tracker) -> list[str]:
    """Pieces in the log that a clear look does not show: a sign of a wrong entry."""
    s, out = tracker.state, []
    for v in range(54):
        if s.buildings[v] and reading.see_vertices[v] > .8 and reading.building[v, 0] > .95:
            out.append(f"{tracker.names[s.owners[v]]}'s {'city' if s.buildings[v] == 2 else 'settlement'} at {tracker.spot((v,))}")
    for e in range(72):
        if s.roads[e] >= 0 and reading.see_edges[e] > .8 and reading.road[e] < .05:
            out.append(f"{tracker.names[s.roads[e]]}'s road at {tracker.spot(tracker.board.edge_vertices[e])}")
    return out
