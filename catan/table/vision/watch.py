"""Turn a stream of readings into table events.

A site counts as changed only after several still, uncovered looks agree. Hands and arms cover sites, and a covered site
says nothing. The rules decide later whether the change makes sense.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from time import time as clock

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
SETTLE = 15.  # Seconds in which people may enter a piece first and place it afterwards.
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
    other: bool = False  # An island, but not the one in the log.
    waiting: bool = False  # A move was just entered that the table does not show yet.
    compared: bool = False  # Looked long enough to compare the table with the log.
    differences: list[Difference] = field(default_factory=list)


@dataclass
class Difference:
    """Something that is not on the table as it is in the log."""

    text: str
    index: int | None = None  # The log entry that is not on the table.
    event: Event | None = None  # What would bring the log up to date.


class Watcher:
    """Follows the table from the moment the camera came on.

    What already lay there then is compared with the log and never recorded without asking. A change is only sure where the
    camera saw the place before it changed.
    """

    def __init__(self, colors: list[str]):
        self.colors = [COLORS.index(c) for c in colors]
        self._road = np.zeros(72)
        self._town = np.zeros((54, 2))  # Something stands here; it is a city.
        self._road_paint = np.zeros((72, len(colors)))
        self._town_paint = np.zeros((54, len(colors)))
        self._robber = np.zeros(19)
        self._road_free = np.zeros(72, bool)  # Seen empty before.
        self._town_free = np.zeros(54, bool)
        self._town_small = np.zeros(54, bool)  # Seen as a settlement before.
        self._robber_at: int | None = None  # Where log and table last agreed on it.
        self._since = clock()  # Entries from before have to be on the table already.
        self._waiting = False
        self._looks = self._no_dice = 0
        self._found: list[tuple[tuple, Event]] = []  # On the table at the last still look, but not in the log.
        self._apart: dict[tuple, int] = {}  # Looks for which the log had something that the table does not show.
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
            out.other = True  # Or a false find.
            return out
        out.events += self._roll(reading, tracker)
        if still:
            self._looks += 1
            self._gather(reading)
            out.events += self._changes(tracker)
        out.differences = self._differences(tracker, still)
        out.waiting = self._waiting
        out.compared = self._looks >= PATIENCE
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
            self._no_dice += 1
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
        first, lay = self._told is None, self._no_dice < 2  # Dice that lay there when the camera came on.
        self._told = dice
        a, b = sorted(d.value for d in dice)
        if first and a + b == (tracker.state.dice_roll or lay and next(
                (e.total for e in reversed(tracker.log) if e.kind == "roll"), None)):
            return []  # The dice of the roll that is already in the log.
        clear = sure >= CLEAR and not (first and lay)
        return [Event(kind="roll", total=a + b, dice=[a, b], source="camera",
                      confidence=round(sure if clear else min(sure, SURE - .01), 3))]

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

        def sure(evidence: float, share: float, known: bool) -> float:
            p = float(1 / (1 + np.exp(-evidence / 1.6))) * share
            return round(p if known else min(p, SURE - .01), 3)

        # Once the log has a piece that stands there, taking the entry back makes the place doubtful again.
        there, large = self._town[:, 0] > ENOUGH, self._town[:, 1]
        built = np.array(s.buildings)
        self._road_free = (self._road_free | (self._road < -ENOUGH)) & ~((np.array(s.roads) >= 0) & (self._road > ENOUGH))
        self._town_free = (self._town_free | (self._town[:, 0] < -ENOUGH)) & ~((built > 0) & there)
        self._town_small = (self._town_small | self._town_free | there & (large < -ENOUGH)) & ~(
            (built == 2) & there & (large > ENOUGH))
        for v in np.flatnonzero(self._town[:, 0] > ENOUGH):
            seat, share = _player(self._town_paint[v])
            if s.buildings[v] == 0:
                found.append((("settlement", v), Event(kind="settlement", seat=seat, site=int(v), source="camera",
                                                       confidence=sure(self._town[v, 0], share, self._town_free[v]))))
            elif s.buildings[v] == 1 and self._town[v, 1] > ENOUGH:
                found.append((("city", v), Event(kind="city", seat=s.owners[v], site=int(v), source="camera",
                                                 confidence=sure(self._town[v, 1], 1, self._town_small[v]))))
        for e in np.flatnonzero(self._road > ENOUGH):
            if s.roads[e] < 0:
                seat, share = _player(self._road_paint[e])
                found.append((("road", e), Event(kind="road", seat=seat, site=int(e), source="camera",
                                                 confidence=sure(self._road[e], share, self._road_free[e]))))
        tile = self._robber_tile(s.robber)
        if tile == s.robber:
            self._robber_at = tile
        elif tile is not None and tile != self._robber_at:  # Else people entered the move before they made it.
            found.append((("robber", tile), Event(kind="robber", tile=tile, source="camera",
                                                  confidence=sure(self._robber[tile], 1, self._robber_at is not None))))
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
        self._found = found
        return self._order(news, s.phase)

    def _robber_tile(self, logged: int) -> int | None:
        tile = int(self._robber.argmax())
        return tile if self._robber[tile] > ENOUGH and (tile == logged or self._robber[logged] < 0) else None

    # ---- Table and log -----------------------------------------------------------------------------------------

    def _differences(self, tracker: Tracker, still: bool) -> list[Difference]:
        s, now = tracker.state, clock()

        def piece(kind: str, seat: int, site: int) -> str:
            spot = tracker.spot(tracker.board.edge_vertices[site] if kind == "road" else (site,))
            return f"{tracker.names[seat]}'s {kind} at {spot}"

        out = [Difference("On the table, not in the log: " + piece(e.kind, e.seat, e.site), event=e)
               for key, e in self._found if self._waited.get(key, 0) > PATIENCE and e.kind != "robber"]
        apart: dict[tuple, Difference] = {}
        self._waiting = False

        def settling(time: float) -> bool:
            self._waiting |= (fresh := time > self._since and now - time < SETTLE)
            return fresh

        def add(kind: str, site: int, text: str) -> None:
            index = next((i for i in range(len(tracker.log) - 1, -1, -1)
                          if tracker.log[i].kind == kind and tracker.log[i].site == site), None)
            if index is None or not settling(tracker.log[index].time):
                apart[kind, site, text] = Difference(text, index)

        def check_paint(kind: str, seat: int, site: int, paint: np.ndarray) -> None:
            other, share = _player(paint)
            if other != seat and share > .97:
                add(kind, site, f"{piece(kind, seat, site)} is in the log, but the piece looks like {tracker.names[other]}'s")

        for e in range(72):
            if s.roads[e] >= 0 and self._road[e] < -ENOUGH:
                add("road", e, "In the log, not on the table: " + piece("road", s.roads[e], e))
            elif s.roads[e] >= 0 and self._road[e] > ENOUGH:
                check_paint("road", s.roads[e], e, self._road_paint[e])
        for v in range(54):
            if not s.buildings[v]:
                continue
            kind = "city" if s.buildings[v] == 2 else "settlement"
            if self._town[v, 0] < -ENOUGH:
                add(kind, v, "In the log, not on the table: " + piece(kind, s.owners[v], v))
            elif self._town[v, 0] > ENOUGH:
                check_paint(kind, s.owners[v], v, self._town_paint[v])
                if kind == "city" and self._town[v, 1] < -ENOUGH:
                    add("city", v, piece("city", s.owners[v], v) + " is in the log, but it looks like a settlement")
        tile = self._robber_tile(s.robber)
        moved = max((e.time for e in tracker.log if e.kind == "robber"), default=0.)
        if tile not in (None, s.robber) and not settling(moved):
            apart["robber", tile, ""] = Difference(
                f"The robber stands on {tracker.place(tile)}, but the log has it on {tracker.place(s.robber)}",
                event=Event(kind="robber", tile=tile))
        self._apart = {key: self._apart.get(key, 0) + still for key in apart}
        return out + [d for key, d in apart.items() if self._apart[key] >= PATIENCE]

    @staticmethod
    def _order(events: list[Event], phase: Phase) -> list[Event]:
        rank = {"robber": 0, "settlement": 2, "city": 3, "road": 1}
        if phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
            rank["road"] = 4
        return sorted(events, key=lambda e: rank[e.kind])


def _player(paint: np.ndarray) -> tuple[int, float]:
    """The seat whose colour fits best, and its share of the evidence."""
    p = np.exp((paint - paint.max()) / 2)
    p /= p.sum()
    return int(p.argmax()), float(p.max())
