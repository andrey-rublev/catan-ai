"""The coach above the game: looks at the screen, thinks, and shows the best moves and where to click.

``Mind`` knows the game and what to show, and works on plain pictures. ``Overlay`` gives it the screen and the windows.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import logging
from threading import Event, Lock, Thread
from time import monotonic
from typing import Callable

import numpy as np

from catan.table import advice
from catan.table.follow import Watch
from catan.table.screen_coach import Sight, Unclear, see

from . import guide
from .guide import Mark, Panel

TICK = .15  # Seconds between two looks.
PATIENCE = 1.5  # How long frames stay on the board while it cannot be read.
DEV = ["Knight", "Road building", "Year of plenty", "Monopoly", "Victory point"]
RESOURCE = ["wood", "brick", "sheep", "wheat", "ore"]


def _cards(counts: list[int]) -> str:
    return " and ".join(f"{n} {RESOURCE[r]}" for r, n in enumerate(counts) if n)


class Mind:
    """Everything between a picture and what is shown. ``think`` turns a sight into advice, in its own thread if that is given."""

    def __init__(self, think: Callable[[Sight], dict] = advice.for_screen, pool: ThreadPoolExecutor | None = None):
        self.think, self.pool = think, pool
        self.watch = Watch()
        self.now, self.dev = "auto", [0] * 5
        self.chosen: int | None = None  # The move whose place is shown.
        self.sight: Sight | None = None  # The position the advice is about.
        self.latest: Sight | None = None  # The last one that could be read, perhaps in the middle of a move.
        self.advice: dict | None = None
        self.unclear = ""
        self.read_at = -99.
        self._seen = self._asked = self._moment = ""
        self._job: tuple[str, Future] | None = None
        self.image: np.ndarray | None = None

    def look(self, image: np.ndarray, at: float) -> bool:
        """Take in one picture (height x width x RGB). True once nothing in the game moves any more."""
        self.image = image
        try:
            sight = see(image, self.now, self.dev if any(self.dev) else None, self.latest, self.watch)
        except Unclear as why:
            self.unclear = str(why)
            return False
        except Exception:  # One odd picture must not end the coach in the middle of a game.
            logging.exception("The coach could not read a picture")
            self.unclear = "I could not read this picture."
            return False
        self.unclear, self.read_at, self.latest = "", at, sight
        if self._moment and self._moment != sight.moment:
            self.now = "auto"  # What the player said by hand holds until the game moves on.
        self._moment = sight.moment
        if sum(self.dev) > sight.dev_cards and sum(sight.held):
            self.dev = sight.held.copy()  # One was played.
        settled, self._seen = sight.look == self._seen, sight.look
        if self._asked not in ("", sight.key):  # The old advice is over. Never point at a move from an earlier position.
            self.advice, self._asked, self.chosen = None, "", None
        if settled and self._asked != sight.key:
            self.sight, self._asked = sight, sight.key
            if self.pool:
                self._job = sight.key, self.pool.submit(self.think, sight)
            else:
                self.advice = self.think(sight)
        return settled

    def hear(self) -> bool:
        """Take the advice if it is ready. True if something new came."""
        if not self._job or not self._job[1].done():
            return False
        (key, job), self._job = self._job, None
        if key != self._asked:
            return False
        try:
            self.advice = job.result()
        except Exception:
            logging.exception("The coach could not judge a position")
            self.advice = dict(moves=[], chances=None, ahead=False, note="I could not judge this position.")
        return True

    def press(self, says: str) -> None:
        """A click on the panel."""
        kind, _, rest = says.partition(" ")
        if kind == "move":
            self.chosen = int(rest)
        elif kind == "dev" and self.latest:
            i = int(rest)
            others = sum(self.dev) - self.dev[i]
            self.dev[i] = (self.dev[i] + 1) % (max(0, self.latest.dev_cards - others) + 1)
        elif kind == "refused" and (i := self._pick()) is not None and (event := self.advice["moves"][i].get("event")):
            self.watch.refuse(event["give"], event["take"])
        elif kind in ("main", "roll"):
            self.now = kind

    # ---- What to show ----

    def _pick(self) -> int | None:
        if not self.advice or not self.advice["moves"]:
            return None
        if self.chosen is not None and self.chosen < len(self.advice["moves"]):
            return self.chosen
        return None if self.advice["ahead"] else 0  # The buttons only work on the player's own turn.

    def marks(self, at: float) -> list[Mark]:
        i = self._pick()
        if i is None or self.latest is None or self.latest.layout is None or self.image is None or at - self.read_at > PATIENCE:
            return []
        move, layout = self.advice["moves"][i], self.latest.layout
        if self.latest.tracker.start.position is None:
            return guide.opening(move, layout)
        found = guide.marks(move, self.image, layout)
        if self.advice["ahead"] and move["kind"].startswith("BUILD_"):
            return found[1:]  # The place alone.
        return found

    def panel(self, at: float) -> Panel:
        s = self.latest
        if s is None:
            return Panel(lines=[self.unclear or "Open your game and make its window large."])
        if at - self.read_at > 4:
            return Panel("I cannot see your game", lines=[self.unclear])
        tracker, state = s.tracker, s.tracker.state
        me, mine = tracker.me, state.current_player == tracker.me
        out = Panel(self._task(s), tracker.start.colors[state.current_player])
        if s.dev_cards and sum(self.dev) != s.dev_cards:
            out.question = f"Which {s.dev_cards} development card{'s' * (s.dev_cards > 1)} do you hold? Click to count."
            out.ask = [(f"{name} {n}", f"dev {i}") for i, (name, n) in enumerate(zip(DEV, self.dev))]
        elif mine and s.rolled is None and tracker.start.position is not None:
            out.question = "Have you rolled yet?"
            out.ask = [("Yes", "main"), ("No", "roll")]
        elif mine and tracker.start.position is not None and state.phase.name == "MAIN":
            out.ask = [("I still have to roll", "roll")]
        elif mine and state.phase.name == "PRE_ROLL":
            out.ask = [("I have rolled", "main")]
        if self.advice is None:
            out.lines.append("Thinking…" if self._asked else "Waiting until the game stands still…")
            return out
        offer = tracker.now.offer
        moves = self.advice["moves"]
        i = self._pick()
        judged = any(m["kind"] in ("ACCEPT", "DECLINE") for m in moves)
        if offer and judged:
            out.lines.append(f"{tracker.names[offer.seat]} offers {_cards(offer.give)} for your {_cards(offer.take)}.")
            if i is not None and self.image is not None and s.layout and not guide.answers(self.image, s.layout):
                out.lines.append("I cannot find the buttons for this offer, so I do not mark one.")
        if i is not None and moves[i]["kind"] == "OFFER" and not self.advice["ahead"]:
            out.ask.append(("Nobody took it", "refused"))
        out.heading = self.advice["note"].rstrip(":").upper() if moves and self.advice["note"] else "PLAN FOR YOUR NEXT TURN" if self.advice["ahead"] else "THIS OFFER" if judged else "YOUR BEST MOVES" if moves else ""
        out.moves = [(m["label"], m["reason"], "" if m["chance"] is None else f"{m['chance']:.0%}") for m in moves]
        out.chosen = -1 if i is None else i
        if not moves:
            out.lines.append(self.advice["note"] or "No move to suggest right now.")
        elif self.advice["ahead"]:
            out.lines.append("Click a move to see its place.")
        if chances := self.advice["chances"]:
            out.lines.append(f"You win {chances[me]:.0%} of the time from here.")
        out.lines += [note for note in s.notes if "development cards" not in note]
        return out

    @staticmethod
    def _task(s: Sight) -> str:
        """The same words as on the coach's page."""
        t = s.tracker
        if n := t.now.pending[t.me]:
            return f"Discard {n} cards"
        if t.state.current_player != t.me:
            return f"{t.names[t.state.current_player]} is playing"
        return dict(ROBBER="Your turn: move the robber", PRE_ROLL="Your turn: roll the dice").get(t.state.phase.name, "Your turn")


class Overlay:
    """The windows, in one thread, and the eye that watches the screen, in another."""

    def __init__(self) -> None:
        self.ending, self.ready = Event(), Event()
        self.error: str | None = None
        self._lock = Lock()
        self._clicks: list[str] = []
        self._shown: tuple[np.ndarray, list, tuple[int, int], tuple | None] | None = None  # Panel, its buttons, its place and the frames.
        self._fixed: tuple[int, int] | None = None  # Where the player dragged the panel.
        self._thread = Thread(target=self._guard, args=(self._windows,), daemon=True, name="coach windows")
        self._eye = Thread(target=self._guard, args=(self._watch,), daemon=True, name="coach eye")

    @property
    def running(self) -> bool:
        return self._thread.is_alive() and not self.ending.is_set()

    def start(self) -> None:
        self._thread.start()
        self.ready.wait(10)
        if self.error:
            raise OSError(self.error)
        self._eye.start()

    def stop(self) -> None:
        self.ending.set()
        for thread in (self._thread, self._eye):
            if thread.is_alive():
                thread.join(5)

    def _guard(self, work: Callable[[], None]) -> None:
        try:
            work()
        except Exception as why:
            logging.exception("The coach over the game stopped")
            self.error = str(why) if isinstance(why, OSError) else "The coach stopped because of an error. Start it again."
        finally:
            self.ending.set()
            self.ready.set()

    def _windows(self) -> None:
        from . import windows as system
        system.sharp()
        self.area, self.scale = system.monitor(), system.size()
        spots: list = []

        def press(x: int, y: int) -> None:
            for (a, b, c, d), says in spots:
                if a <= x < c and b <= y < d:
                    if says == "stop":
                        self.ending.set()
                    else:
                        with self._lock:
                            self._clicks.append(says)
                    return

        def moved(x: int, y: int) -> None:
            self._fixed = x - self.area[0], y - self.area[1]

        frames = system.Layer("Catan AI marks")
        panel = system.Layer("Catan AI coach", press, moved)
        panel.grip = panel.keep = int(guide.GRIP * self.scale)
        self.ready.set()
        drawn = None
        try:
            while not self.ending.wait(.02):
                system.pump()
                with self._lock:
                    shown = self._shown
                if shown is drawn or shown is None:
                    continue
                pixels, buttons, place, marks = drawn = shown
                spots[:] = buttons
                if marks:
                    frames.show(marks[0], self.area[0] + marks[1], self.area[1] + marks[2])
                else:
                    frames.hide()
                x, y = self._fixed or place
                panel.show(pixels, self.area[0] + x, self.area[1] + y)
        finally:
            frames.close()
            panel.close()

    def _watch(self) -> None:
        from . import windows as system
        system.sharp()
        eye = system.Eye(self.area)
        pool = ThreadPoolExecutor(1, "coach thinks")
        try:
            self._follow(eye.look, Mind(pool=pool))
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
            eye.close()

    def _follow(self, look: Callable[[], np.ndarray | None], mind: Mind) -> None:
        last, calm, wait, said = None, False, 0., None
        place, blocked = (24, max(24, self.area[3] // 2)), 0
        while not self.ending.wait(max(.03, wait)):
            began = monotonic()
            with self._lock:
                clicks, self._clicks = self._clicks, []
            for says in clicks:
                mind.press(says)
            frame = look()
            if frame is not None and (clicks or not calm or last is None or not np.array_equal(frame, last)):
                last = frame.copy()
                calm = mind.look(np.ascontiguousarray(last[..., 2::-1]), began)
            elif frame is not None and calm:
                mind.read_at = began  # Nothing changed, so what was read still holds.
            mind.hear()
            panel, marks = mind.panel(began), mind.marks(began)
            pixels = None
            if (now := repr((panel, marks))) != said:
                pixels, spots = guide.draw_panel(panel, self.scale)
            layout = mind.latest.layout if mind.latest and began - mind.read_at < 1 else None
            if layout and mind.image is not None and (pixels is not None or not calm):
                height, width = (pixels if pixels is not None else self._shown[0]).shape[:2]
                taken = guide.busy(mind.image, layout)
                where = guide.place(taken, width, height, layout.at((-6, 6)), place)[:2]
                # A passing animation must not chase the panel around.
                blocked = blocked + 1 if where != place else 0
                if blocked > 3 or said is None or pixels is not None and blocked:
                    place, blocked, said = where, 0, None
            if said is None and pixels is None:
                pixels, spots = guide.draw_panel(panel, self.scale)
            if pixels is not None:
                said = now
                with self._lock:
                    self._shown = pixels, spots, place, guide.draw_marks(marks, self.scale)
            spent = monotonic() - began
            wait = max(TICK - spent, spent)  # Never more than half of one processor thread.


_current: Overlay | None = None
_starting = Lock()


def start() -> None:
    global _current
    with _starting:
        if _current and _current.running:
            return
        fresh = Overlay()
        fresh.start()
        _current = fresh


def stop() -> None:
    if _current:
        _current.stop()


def status() -> dict:
    return dict(running=bool(_current and _current.running), error=_current.error if _current else None)
