"""One table: the tracked game plus the inbox where camera and microphone reports meet the rules."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import count
from time import time as clock
from typing import Any

from catan.engine import Phase

from .events import SURE, Event, Source, Verdict
from .tracker import Rejected, Start, Tracker

MATCH = 20.  # Seconds in which a second source confirms or contradicts the first.
QUICK = 8.  # The same for dice. After that, other dice are the next player's roll.
EXPIRE = 60.  # An unanswered question disappears.
MOST = 3  # Questions on screen.
PIECES = ("road", "settlement", "city", "robber")
SLOTS = {
    "roll": ("total",), "road": ("site",), "settlement": ("site",), "city": ("site",), "monopoly": ("resource",),
    "plenty": ("cards",), "robber": ("tile", "victim", "card"), "discard": ("cards",), "trade": ("give", "take", "partner"),
    "bank": ("give", "take"), "offer": ("give", "take", "partner"), "recount": ("cards", "total"),
}


@dataclass
class Question:
    """A report that needs one tap: yes, no, or a missing detail."""

    id: int
    event: Event
    reason: str
    field: str  # "" asks yes or no.
    options: list[int]
    replaces: int | None = None  # The log entry that this report contradicts.


def merge(a: Event, b: Event) -> Event | None:
    """Two reports of one fact, or None if they differ."""
    if a.kind != b.kind or (a.seat is not None and b.seat is not None and a.seat != b.seat):
        return None
    data: dict[str, Any] = {}
    for name in SLOTS.get(a.kind, ()):
        x, y = getattr(a, name), getattr(b, name)
        if x is not None and y is not None and x != y:
            return None
        data[name] = x if x is not None else y
    if a.seat is None:
        data["seat"] = b.seat
    if a.source == b.source:
        # Hearing or seeing something twice from one source repeats its mistakes too.
        data["confidence"] = max(a.confidence, b.confidence)
    else:
        data["confidence"] = 1 - (1 - a.confidence) * (1 - b.confidence)
        data["also"] = sorted({*a.also, b.source})
    data["heard"] = a.heard or b.heard
    data["typed"] = a.typed or b.typed
    return a.model_copy(update=data)


class Session:
    def __init__(self, start: Start, tracker: Tracker | None = None):
        self.tracker = tracker or Tracker(start)
        self.questions: list[Question] = []
        self.notes: list[dict] = []  # What was just seen or heard, and what became of it.
        self._denied: list[Event] = []  # Pieces that people took back. A camera would insist.
        self.rev = 0
        self._ids = count(1)

    # ---- People -----------------------------------------------------------------------------------------------

    def enter(self, event: Event, force: bool = False) -> list[Event]:
        """A person's entry. They may overrule doubts, and their word needs no second source."""
        event = event.model_copy(update=dict(time=event.time or clock()))
        added = self.tracker.add(event, force)
        self._changed(added[-1])
        return added

    def answer(self, key: int, yes: bool, value: Any = None) -> list[Event]:
        """Settle a question. ``value`` fills the missing detail."""
        question = next((q for q in self.questions if q.id == key), None)
        if question is None:
            raise KeyError("That question is no longer open")
        if not yes:
            self._deny(question.event)
            self._drop(question)
            return []
        event = question.event
        if question.field:
            if value is None:
                raise ValueError("Choose an answer")
            event = Event(**{**event.model_dump(), question.field: value})
        if question.replaces is not None:
            self.tracker.correct(question.replaces, event)
            added = [event]
        else:
            try:
                added = self.tracker.add(event, force=not question.field)
            except Rejected as refused:
                # One answer can lead to the next question, such as which card was stolen.
                self._drop(question)
                if refused.verdict.status != "impossible":
                    self._ask(refused.verdict)
                    return []
                raise
        self._drop(question)
        self._changed(added[-1])
        return added

    def undo(self) -> list[Event]:
        gone = self.tracker.undo()
        for event in gone:
            self._deny(event)
        self._review()
        return gone

    def redo(self) -> list[Event]:
        back = self.tracker.redo()
        self._review()
        return back

    def correct(self, index: int, event: Event | None) -> list[int]:
        self._deny(self.tracker.log[index])
        if event is not None:
            event = event.model_copy(update=dict(time=self.tracker.log[index].time))
        review = self.tracker.correct(index, event)
        self._review()
        return review

    def _deny(self, event: Event) -> None:
        if event.kind in PIECES:
            self._denied = [*self._denied[-20:], event.model_copy(update=dict(time=clock()))]

    def quiet(self, sources: set[Source]) -> None:
        """These sensors were switched off, so what they suggested goes too. The game and its history stay."""
        self.questions = [q for q in self.questions if q.event.by_hand or not {q.event.source, *q.event.also} <= sources]
        self.notes = [n for n in self.notes if n["typed"] or n["source"] not in sources]
        self.rev += 1

    # ---- Camera and microphone --------------------------------------------------------------------------------

    def report(self, event: Event) -> str:
        """Weigh a sensor report. Returns recorded, asked, confirmed or ignored."""
        event = event.model_copy(update=dict(time=event.time or clock()))
        result = self._weigh(event)
        self.notes.append(dict(source=event.source, text=event.heard or self.tracker.describe(event),
                               result=result, time=event.time, typed=event.typed))
        del self.notes[:-12]
        self.rev += 1
        return result

    def _weigh(self, event: Event) -> str:
        self._expire(event.time)
        if event.source == "camera" and any(merge(no, event) for no in self._denied if event.time - no.time < EXPIRE or (
                no.kind != "robber" and "camera" in (no.source, *no.also))):
            return "ignored"
        for question in list(self.questions):
            both = merge(question.event, event)
            if both is not None and question.replaces is None:
                self._drop(question)
                return "confirmed" if self._decide(both) == "recorded" else "asked"
        known = self._recent(event)
        if known is not None:
            index, entry = known
            both = merge(entry, event)
            if both is not None:
                if event.source not in (entry.source, *entry.also):
                    self.tracker.log[index] = entry.model_copy(update=dict(confidence=both.confidence, also=both.also))
                return "confirmed"
            if event.kind == "roll" and not entry.by_hand:
                # Two sources disagree about the same dice.
                self._ask(Verdict("doubt", event.model_copy(update=dict(seat=entry.seat)),
                                  f"I noted {entry.total}, but now I get {event.total}"), index)
                return "asked"
            if event.kind == "roll":
                return "ignored"  # A person's own entry wins.
        elif event.kind == "roll" and (mine := self._unseen_roll(event)) is not None:
            entry = self.tracker.log[mine]
            if entry.total == event.total:
                self.tracker.log[mine] = entry.model_copy(update=dict(also=sorted({*entry.also, event.source})))
                return "confirmed"
            # Either the entry is wrong or the next player has rolled already.
            event = event.model_copy(update=dict(confidence=min(event.confidence, SURE - .01)))
        return self._decide(event)

    def _unseen_roll(self, event: Event) -> int | None:
        """This turn's roll, if a person entered it and this sensor has not reported any dice since."""
        for i in range(len(self.tracker.log) - 1, -1, -1):
            entry = self.tracker.log[i]
            if entry.kind == "end":
                return None
            if entry.kind == "roll":
                return i if entry.by_hand and event.source not in (entry.source, *entry.also) else None
        return None

    def _recent(self, event: Event) -> tuple[int, Event] | None:
        """An entry that this report may be about."""
        log = self.tracker.log
        for i in range(len(log) - 1, max(-1, len(log) - 7), -1):
            entry = log[i]
            age = event.time - entry.time if entry.time else 0
            if age > MATCH or (event.kind == "roll" and age > QUICK):
                break
            if entry.kind == event.kind and (merge(entry, event) is not None or event.kind == "roll"):
                return i, entry
            if entry.kind == "end" and event.kind != "end":
                break
        return None

    def _decide(self, event: Event) -> str:
        verdict = self.tracker.check(event)
        if verdict.status == "impossible":
            return "ignored"
        if verdict.status == "ok" and event.confidence >= SURE:
            added = self.tracker.add(event)
            self._changed(added[-1])
            return "recorded"
        # Doubtful talk is usually just talk. Doubtful pieces on the board are worth a question.
        if event.confidence < .4 or (verdict.status == "doubt" and event.source == "voice" and not event.also
                                     and event.confidence < .7):
            return "ignored"
        self._ask(verdict)
        return "asked"

    def _ask(self, verdict: Verdict, replaces: int | None = None) -> None:
        field = verdict.field if verdict.status == "needs" else ""
        reason = verdict.reason or self.tracker.describe(verdict.event) + "?"
        self.questions = [q for q in self.questions if (q.event.kind, q.field) != (verdict.event.kind, field)]
        self.questions.append(Question(next(self._ids), verdict.event, reason, field, verdict.options, replaces))
        del self.questions[:-MOST]
        self.rev += 1

    def _drop(self, question: Question) -> None:
        self.questions = [q for q in self.questions if q is not question]
        self.rev += 1

    def _expire(self, now: float) -> None:
        self.questions = [q for q in self.questions if not q.event.time or now - q.event.time < EXPIRE]

    def _changed(self, entry: Event) -> None:
        """An entry can answer open questions, or make them pointless."""
        if entry.by_hand:
            self._denied = [no for no in self._denied if merge(no, entry) is None]
        self.questions = [q for q in self.questions if merge(q.event, entry) is None
                          and not (q.event.kind == entry.kind == "roll")]  # One throw has one result.
        self._review()

    def _review(self) -> None:
        keep = []
        for q in self.questions:
            verdict = self.tracker.check(q.event)
            if q.replaces is None and verdict.status != "impossible":
                keep.append(q)
        self.questions = keep
        self.rev += 1

    # ---- Reading ----------------------------------------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        """Everything the screen shows. Rivals' hands appear as what is known about them, never as facts."""
        t = self.tracker
        s, belief = t.state, t.belief
        seat = s.current_player
        phase = s.phase.name
        board = {k: getattr(t.board, k) for k in (
            "tile_xy", "vertex_xy", "edge_vertices", "harbors", "resources", "numbers", "vertex_tiles")}
        board["harbor_edges"] = t.start.island.harbor_edges
        sites = dict(road=[], settlement=[], city=[], robber=[])
        if s.phase in (Phase.SETUP_ROAD, Phase.FREE_ROAD, Phase.MAIN):
            sites["road"] = t.road_sites(seat)
        if s.phase in (Phase.SETUP_SETTLEMENT, Phase.MAIN):
            sites["settlement"] = t.settlement_sites(seat)
        if s.phase == Phase.MAIN:
            sites["city"] = t.city_sites(seat)
        if not t.over and s.phase not in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
            sites["robber"] = [i for i in range(19) if i != s.robber]
        offer = t.now.offer
        return dict(
            rev=self.rev, board=board, players=t.names, colors=t.start.colors, me=t.me, phase=phase, turn=s.turn,
            current_player=seat, turn_player=s.turn_player, dice_roll=s.dice_roll, robber=s.robber, owners=s.owners,
            buildings=s.buildings, roads=s.roads, free_roads=s.free_roads, pending=t.now.pending, winner=s.winner,
            points=[t.points(q) for q in range(len(t.names))], knights=s.knights, longest_road=s.longest_road,
            largest_army=s.largest_army, road_lengths=s.road_lengths, trade_rates=s.trade_rates,
            dev_counts=[sum(c) for c in s.dev_cards], dev_cards=s.dev_cards[t.me], deck_size=len(s.dev_deck),
            card_counts=belief.totals(), hand=belief.best()[t.me].tolist(), bank=(19 - belief.best().sum(0)).tolist(),
            hands=[belief.summary(q) for q in range(len(t.names))], uncounted=t.uncounted(), sites=sites,
            victims={str(i): t.victims(i, s.turn_player) for i in sites["robber"]},
            offer=offer and dict(asdict(offer), text=t.describe(Event(
                kind="offer", seat=offer.seat, give=offer.give, take=offer.take, partner=offer.to))),
            log=[dict(index=i, text=t.describe(e), source=e.source, also=e.also, implied=e.implied, forced=e.forced,
                      kind=e.kind, seat=e.seat, heard=e.heard, confidence=round(e.confidence, 2))
                 for i, e in list(enumerate(t.log))[-60:]],
            entries=len(t.log), can_redo=bool(t.redo_stack), notes=self.notes[-5:],
            questions=[dict(id=q.id, text=q.reason, what=t.describe(q.event), field=q.field, options=q.options,
                            kind=q.event.kind, seat=q.event.seat, source=q.event.source, heard=q.event.heard,
                            replaces=q.replaces) for q in self.questions],
            warnings=t.start.island.warnings())
