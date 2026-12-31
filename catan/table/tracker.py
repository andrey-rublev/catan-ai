"""A physical game, rebuilt from what people at the table can know.

The board, pieces and card counts are exact. Rivals' resource hands are a ``Belief``. The engine's rules say which
events are possible, but a person always has the last word: real tables make mistakes, and every entry can be undone.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from random import Random
from typing import Callable

import numpy as np
from pydantic import BaseModel, Field, model_validator

from catan.engine import Board, Phase, PublicView, State, actions as A
from catan.engine.board import COAST, DESERT, EDGE_VERTICES, GENERIC, HARBOR_EDGES, TILE_VERTICES, VERTEX_EDGES, VERTEX_NEIGHBORS, VERTEX_TILES
from catan.engine.roads import BoardIndex, holder

from .belief import Belief
from .events import CARDS, RESOURCES, Event, Verdict, bundle_text

ROAD, SETTLEMENT, CITY, CARD = (1, 1, 0, 0, 0), (1, 1, 1, 1, 0), (0, 0, 0, 2, 3), (0, 0, 1, 1, 1)
COSTS = {"road": ROAD, "settlement": SETTLEMENT, "city": CITY, "buy": CARD}
PLAYS = {"knight": 0, "road_building": 1, "plenty": 2, "monopoly": 3}
USUAL_TERRAIN = {0: 4, 1: 3, 2: 4, 3: 4, 4: 3, DESERT: 1}
USUAL_NUMBERS = {2: 1, 12: 1, **{n: 2 for n in (3, 4, 5, 6, 8, 9, 10, 11)}}
SETUP = (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD)


class Island(BaseModel):
    """The board as laid out on the table. Harbours may sit anywhere on the coast."""

    resources: list[int] = Field(min_length=19, max_length=19)
    numbers: list[int] = Field(min_length=19, max_length=19)
    harbors: list[int] = Field(max_length=15)
    harbor_edges: list[int] = list(HARBOR_EDGES)

    @model_validator(mode="after")
    def possible(self) -> Island:
        if not all(-1 <= r <= 4 for r in self.resources) or DESERT not in self.resources:
            raise ValueError("The island needs five kinds of land and a desert")
        for r, n in zip(self.resources, self.numbers):
            if (r == DESERT) != (n == 0) or n not in (0, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12):
                raise ValueError("Every tile except the desert needs a number from 2 to 12, but not 7")
        ends = [v for e in self.harbor_edges if e in COAST for v in EDGE_VERTICES[e]]
        if (len(self.harbors) != len(self.harbor_edges) or len(ends) != 2 * len(self.harbors)
                or len(set(ends)) != len(ends) or not all(0 <= h <= GENERIC for h in self.harbors)):
            raise ValueError("Harbors belong on separate coast edges")
        return self

    def warnings(self) -> list[str]:
        """Counts that differ from the usual set. Allowed, because people own different sets."""
        found = []
        for r, usual in USUAL_TERRAIN.items():
            if (n := self.resources.count(r)) != usual:
                found.append(f"{n} {'desert' if r < 0 else RESOURCES[r]} tiles instead of {usual}")
        found += [f"{self.numbers.count(n)} tokens with {n} instead of {usual}"
                  for n, usual in USUAL_NUMBERS.items() if self.numbers.count(n) != usual]
        if sorted(self.harbors) != [0, 1, 2, 3, 4, 5, 5, 5, 5]:
            found.append("an unusual mix of harbors")
        return found

    def board(self) -> Board:
        ports = [-1] * 54
        for e, port in zip(self.harbor_edges, self.harbors):
            for v in EDGE_VERTICES[e]:
                ports[v] = port
        rolls = tuple(tuple(t for t, n in enumerate(self.numbers) if n == roll and n) for roll in range(13))
        return Board(tuple(self.resources), tuple(self.numbers), tuple(self.harbors), tuple(ports), rolls)

    @classmethod
    def of(cls, board: Board) -> Island:
        return cls(resources=list(board.resources), numbers=list(board.numbers), harbors=list(board.harbors))


class Position(BaseModel):
    """A game that is already under way."""

    owners: list[int] = Field(min_length=54, max_length=54)
    buildings: list[int] = Field(min_length=54, max_length=54)
    roads: list[int] = Field(min_length=72, max_length=72)
    robber: int = Field(ge=0, le=18)
    counts: list[int]  # Resource cards per seat.
    hand: list[int] = Field(min_length=5, max_length=5)  # The advised seat's cards.
    dev_counts: list[int]
    dev_cards: list[int] = Field(default=[0] * 5, min_length=5, max_length=5)
    knights: list[int]
    dev_played: int = Field(default=0, ge=0, le=6)  # Action cards other than knights played so far.
    bank: list[int] | None = None
    largest_army: int | None = None
    longest_road: int | None = None
    turn_player: int = 0
    rolled: bool = False
    dice: int = Field(default=0, ge=0, le=12)
    turn: int | None = Field(default=None, ge=1, le=400)


class Start(BaseModel):
    island: Island
    players: list[str] = Field(min_length=2, max_length=4)  # In turn order, the first player first.
    colors: list[str] = []
    me: int = 0  # The seat that gets advice. Only its cards are ever entered.
    position: Position | None = None

    @model_validator(mode="after")
    def sensible(self) -> Start:
        n = len(self.players)
        self.players = [name.strip()[:20] or f"Player {i + 1}" for i, name in enumerate(self.players)]
        if len({p.casefold() for p in self.players}) != n:
            raise ValueError("Give every player a different name")
        if not 0 <= self.me < n or (self.colors and (len(self.colors) != n or len(set(self.colors)) != n)):
            raise ValueError("Choose one of the players, and a different color for each")
        if self.position:
            problems = check_position(self, self.position)
            if problems:
                raise ValueError(". ".join(problems))
        return self


def check_position(start: Start, p: Position) -> list[str]:
    """Everything that would make a typed position unusable, in words for the person who typed it."""
    n, names, found = len(start.players), start.players, []
    if any(len(x) != n for x in (p.counts, p.dev_counts, p.knights)) or not 0 <= p.turn_player < n:
        return ["Enter the card counts of every player"]
    if min(*p.counts, *p.hand, *p.dev_counts, *p.dev_cards, *p.knights, *(p.bank or [0])) < 0:
        return ["Card counts cannot be negative"]
    if any(not -1 <= o < n or (o < 0) != (b == 0) or b not in (0, 1, 2) for o, b in zip(p.owners, p.buildings)):
        return ["A building needs an owner"]
    if any(not -1 <= o < n for o in p.roads):
        return ["A road needs an owner"]
    for v, owner in enumerate(p.owners):
        if owner >= 0 and any(p.owners[u] >= 0 and u > v for u in VERTEX_NEIGHBORS[v]):
            found.append("Two buildings are only one road apart")
            break
    for s, name in enumerate(names):
        for size, limit, what in ((1, 5, "settlements"), (2, 4, "cities")):
            if sum(o == s and b == size for o, b in zip(p.owners, p.buildings)) > limit:
                found.append(f"{name} has more than {limit} {what}")
        if p.roads.count(s) > 15:
            found.append(f"{name} has more than 15 roads")
    if sum(p.hand) != p.counts[start.me]:
        found.append(f"{names[start.me]}'s cards do not match the count")
    if sum(p.dev_cards) != p.dev_counts[start.me]:
        found.append(f"{names[start.me]}'s development cards do not match the count")
    if sum(p.dev_counts) + sum(p.knights) + p.dev_played > 25 or sum(p.knights) + p.dev_cards[0] > 14 or any(
            c > limit for c, limit in zip(p.dev_cards, (14, 2, 2, 2, 5))):
        found.append("There are more development cards than in the game")
    if not found:
        try:
            Belief.deal(p.counts, {start.me: p.hand}, p.bank, np.random.default_rng(0))
        except ValueError as error:
            found.append(str(error))
    return found


class Rejected(ValueError):
    def __init__(self, verdict: Verdict):
        super().__init__(verdict.reason)
        self.verdict = verdict


MOVES_ON = {"road", "settlement", "city", "buy", "bank", "knight", "road_building", "plenty", "monopoly"}


@dataclass
class Offer:
    seat: int
    give: list[int]
    take: list[int]
    to: int | None
    replies: dict[int, bool]


class Snapshot:
    """Everything that one undo step must restore."""

    def __init__(self, state: State, belief: Belief, offer: Offer | None, pending: list[int]):
        self.state, self.belief, self.offer, self.pending = state, belief, offer, pending

    def copy(self) -> Snapshot:
        offer = self.offer and replace(self.offer, replies=dict(self.offer.replies))
        return Snapshot(self.state.clone(share_rng=True), self.belief.copy(), offer, self.pending.copy())


class Tracker:
    def __init__(self, start: Start):
        self.start, self.names, self.me = start, start.players, start.me
        self.board = start.island.board()
        self.now = self._begin()
        self.log: list[Event] = []
        self.redo_stack: list[list[Event]] = []
        self._before: list[Snapshot] = []

    # ---- Reading ----------------------------------------------------------------------------------------------

    @property
    def state(self) -> State:
        return self.now.state

    @property
    def belief(self) -> Belief:
        return self.now.belief

    @property
    def over(self) -> bool:
        return self.state.phase == Phase.OVER

    @property
    def next_seat(self) -> int:
        return (self.state.turn_player + 1) % len(self.names)

    def _begin(self) -> Snapshot:
        n, p = len(self.names), self.start.position
        s = State(self.board, n, Random(0), 500, player_trades=True)
        s.dev_deck = [0] * 25  # Only its size is public.
        if p is None:
            return Snapshot(s, Belief.empty(n), None, [0] * n)
        s.owners, s.buildings, s.roads, s.robber = p.owners.copy(), p.buildings.copy(), p.roads.copy(), p.robber
        s.setup_index = 2 * n
        for v, owner in enumerate(p.owners):
            if owner >= 0:
                self._port(s, owner, v)
        index = BoardIndex(s)
        for seat in range(n):
            index.update_roads(s, seat)
        s.knights = p.knights.copy()
        s.longest_road = p.longest_road if p.longest_road is not None else holder(s.road_lengths, None, 5)
        s.largest_army = p.largest_army if p.largest_army is not None else holder(s.knights, None, 3)
        s.dev_cards = [[c, 0, 0, 0, 0] for c in p.dev_counts]
        s.dev_cards[self.me] = p.dev_cards.copy()
        s.dev_deck = [0] * (25 - sum(p.dev_counts) - sum(p.knights) - p.dev_played)
        s.turn_player = s.current_player = p.turn_player
        s.phase = Phase.MAIN if p.rolled else Phase.PRE_ROLL
        s.dice_roll = (p.dice or 6) if p.rolled else 0
        points = sum(map(s.visible_vp, range(n)))
        # The model reads the turn number. Guess it from the score when nobody counted.
        s.turn = max(2, p.turn or 5 + 5 * (points - 2 * n) // 2)
        belief = Belief.deal(p.counts, {self.me: p.hand}, p.bank, np.random.default_rng(0))
        return Snapshot(s, belief, None, [0] * n)

    @staticmethod
    def _port(s: State, seat: int, v: int) -> None:
        port = s.board.vertex_harbor[v]
        if port == GENERIC:
            s.trade_rates[seat] = [min(3, rate) for rate in s.trade_rates[seat]]
        elif port != -1:
            s.trade_rates[seat][port] = 2

    def rng(self) -> np.random.Generator:
        """Replaying the same log draws the same samples."""
        return np.random.default_rng(len(self.log))

    def view(self, seat: int | None = None, hands: np.ndarray | None = None) -> PublicView:
        """What ``seat`` may know. Rivals' cards only enter as counts.

        ``hands`` stands in for the most likely hands when judging one possible world.
        """
        seat = self.me if seat is None else seat
        s = self.state.clone(share_rng=True)
        row = self.belief.best() if hands is None else hands
        s.resources = row.tolist()
        s.bank = (19 - row.sum(0)).tolist()
        s.pending_discards = self.now.pending.copy()
        if self.now.pending[seat]:
            s.phase, s.current_player = Phase.DISCARD, seat
        offer, code = self.now.offer, self.offer_code()
        if offer and code is not None and s.phase == Phase.MAIN:
            if code not in s.offers:  # An offer to the player whose turn it is.
                s.offers = (*s.offers, code)[-A.MAX_OFFERS:]
            s.pending_offer = code
            s.accepted = tuple(q for q, yes in sorted(offer.replies.items()) if yes and q != s.turn_player)
            if seat == s.turn_player or offer.to in (None, seat) or offer.seat == seat:
                s.current_player = seat
        return s.public_view(seat)

    def offer_code(self) -> int | None:
        """The open offer in the engine's vocabulary: one kind for another, at most two cards each way."""
        offer = self.now.offer
        if offer is None:
            return None
        give, take = offer.give, offer.take
        if offer.seat != self.state.turn_player:
            if offer.to not in (None, self.state.turn_player):
                return None
            give, take = take, give
        codes = []
        for side in (give, take):
            kinds = [(r, n) for r, n in enumerate(side) if n]
            if len(kinds) != 1 or kinds[0][1] > 2:
                return None
            codes.append(kinds[0][0] + 5 * (kinds[0][1] - 1))
        return None if codes[0] % 5 == codes[1] % 5 else A.encode(A.Action(A.ActionType.OFFER, *codes))

    def uncounted(self) -> list[int]:
        """Seats whose number of cards is unclear, because the bank may have run out. A quick count settles it.

        Hands are public in size, so this only happens when unseen cards decide whether the bank could pay everyone.
        """
        sizes = self.belief.hands.sum(2)
        unclear = set(np.flatnonzero((sizes != sizes[0]).any(0)).tolist())
        if (self.belief.hands[:, self.me] != self.belief.hands[0, self.me]).any():
            unclear.add(self.me)
        return sorted(unclear)

    def points(self, seat: int) -> int:
        return self.state.visible_vp(seat) + (self.state.dev_cards[seat][4] if seat == self.me else 0)

    def road_sites(self, seat: int) -> list[int]:
        s = self.state
        if s.phase == Phase.SETUP_ROAD:
            return [e for e in VERTEX_EDGES[s.setup_vertex] if s.roads[e] == -1]
        return sorted(BoardIndex(s).frontiers[seat]) if s.roads.count(seat) < 15 else []

    def settlement_sites(self, seat: int) -> list[int]:
        s, index = self.state, BoardIndex(self.state)
        if s.phase in SETUP:
            return sorted(index.available)
        return sorted(index.available.intersection(index.graphs[seat])) if len(index.settlements[seat]) < 5 else []

    def city_sites(self, seat: int) -> list[int]:
        index = BoardIndex(self.state)
        return sorted(index.settlements[seat]) if index.cities[seat] < 4 else []

    def victims(self, tile: int, thief: int) -> list[int]:
        s, totals = self.state, self.belief.totals()
        return sorted({s.owners[v] for v in TILE_VERTICES[tile]} - {-1, thief} - {q for q, n in enumerate(totals) if not n})

    # ---- Judging ----------------------------------------------------------------------------------------------

    def check(self, event: Event) -> Verdict:
        """The rules' view of an event, without changing anything."""
        event = event.model_copy()
        if event.seat is not None and event.seat >= len(self.names):
            return Verdict("impossible", event, "There is no such player")
        rule: Callable[[Event], Verdict | None] = getattr(self, "_check_" + event.kind)
        if self.over and event.kind not in ("recount", "win"):
            return Verdict("impossible", event, "The game is over")
        return rule(event) or Verdict("ok", event)

    def _name(self, seat: int) -> str:
        return self.names[seat]

    def _acting(self, e: Event) -> Verdict | None:
        """Fill in the seat, and check that it may act in the main phase."""
        s = self.state
        if e.seat is None:
            e.seat = s.turn_player
        who = self._name(e.seat)
        if s.phase in SETUP:
            return Verdict("impossible", e, "The first settlements and roads come first")
        if self.now.pending[self.me]:
            return Verdict("impossible", e, f"{self._name(self.me)} still has to discard {self.now.pending[self.me]} cards")
        if s.phase in (Phase.DISCARD, Phase.ROBBER):
            return Verdict("doubt", e, "The robber has not been moved yet")
        if e.seat != s.turn_player:
            return Verdict("doubt", e, f"It is {self._name(s.turn_player)}'s turn, not {who}'s")
        if s.phase == Phase.PRE_ROLL:
            return Verdict("doubt", e, f"{who} has not rolled yet")
        return None

    def _afford(self, e: Event, cost: list[int] | tuple[int, ...]) -> Verdict | None:
        chance = self.belief.affords(e.seat, cost)
        if chance > .02:
            return None
        who = self._name(e.seat)
        if self.belief.sampled and e.seat != self.me and self.belief.totals()[e.seat] >= sum(cost):
            return None
        return Verdict("doubt", e, f"{who} should not have {bundle_text(list(cost))}", chance=chance)

    def _check_roll(self, e: Event) -> Verdict | None:
        s = self.state
        if e.dice:
            e.total = sum(e.dice)
        if e.total is None:
            return Verdict("needs", e, "What did the dice show?", "total", list(range(2, 13)))
        if not 2 <= e.total <= 12:
            return Verdict("impossible", e, "Two dice show 2 to 12")
        if s.phase in SETUP:
            return Verdict("impossible", e, "The first settlements and roads come first")
        if s.phase == Phase.PRE_ROLL:
            if e.seat is None:
                e.seat = s.turn_player
            return None if e.seat == s.turn_player else Verdict("doubt", e, f"It is {self._name(s.turn_player)}'s roll")
        if s.phase in (Phase.DISCARD, Phase.ROBBER):
            return Verdict("impossible", e, "The robber has not been moved yet")
        # Few people announce the end of a turn. The next roll does.
        if e.seat not in (None, self.next_seat):
            return Verdict("doubt", e, f"{self._name(e.seat)} already rolled" if e.seat == s.turn_player else
                           f"{self._name(self.next_seat)} rolls next")
        e.seat = self.next_seat
        return Verdict("ok", e, implied=[Event(kind="end", seat=s.turn_player, implied=True, source=e.source)])

    def _check_road(self, e: Event) -> Verdict | None:
        s = self.state
        if s.phase == Phase.SETUP_SETTLEMENT:
            return Verdict("impossible", e, f"{self._name(s.current_player)} places a settlement first")
        if s.phase == Phase.SETUP_ROAD or s.phase == Phase.FREE_ROAD:
            e.seat = s.current_player if e.seat is None else e.seat
            problem = None if e.seat == s.current_player else Verdict(
                "impossible", e, f"{self._name(s.current_player)} places a road now")
        else:
            problem = self._acting(e)
            if problem and problem.status == "impossible":
                return problem
        sites = self.road_sites(e.seat)
        if e.site is None:
            return problem or Verdict("needs", e, f"Where is {self._name(e.seat)}'s new road?", "site", sites)
        if s.roads[e.site] != -1:
            return Verdict("impossible", e, f"{self._name(s.roads[e.site])} already has a road there")
        if s.roads.count(e.seat) >= 15:
            return Verdict("impossible", e, f"{self._name(e.seat)} has no roads left")
        if problem:
            return problem
        if e.site not in sites:
            return Verdict("impossible" if s.phase == Phase.SETUP_ROAD else "doubt", e,
                           f"That road does not touch {self._name(e.seat)}'s network")
        return self._afford(e, ROAD) if s.phase == Phase.MAIN else None

    def _check_settlement(self, e: Event) -> Verdict | None:
        s = self.state
        problem = None
        if s.phase == Phase.SETUP_ROAD:
            return Verdict("impossible", e, f"{self._name(s.current_player)} places a road first")
        if s.phase == Phase.SETUP_SETTLEMENT:
            e.seat = s.current_player if e.seat is None else e.seat
            if e.seat != s.current_player:
                return Verdict("impossible", e, f"{self._name(s.current_player)} places a settlement now")
        else:
            problem = self._acting(e)
            if problem and problem.status == "impossible":
                return problem
        sites = self.settlement_sites(e.seat)
        if e.site is None:
            return problem or Verdict("needs", e, f"Where is {self._name(e.seat)}'s new settlement?", "site", sites)
        if e.site >= 54:
            return Verdict("impossible", e, "There is no such corner")
        if s.owners[e.site] != -1:
            return Verdict("impossible", e, f"{self._name(s.owners[e.site])} already has a building there")
        if any(s.owners[v] != -1 for v in VERTEX_NEIGHBORS[e.site]):
            return Verdict("impossible", e, "That corner is too close to another building")
        if len(BoardIndex(s).settlements[e.seat]) >= 5:
            return Verdict("impossible", e, f"{self._name(e.seat)} has no settlements left")
        if problem:
            return problem
        if e.site not in sites:
            return Verdict("doubt", e, f"{self._name(e.seat)} has no road to that corner")
        return self._afford(e, SETTLEMENT) if s.phase == Phase.MAIN else None

    def _check_city(self, e: Event) -> Verdict | None:
        problem = self._acting(e)
        if problem and problem.status == "impossible":
            return problem
        s, sites = self.state, self.city_sites(e.seat)
        if e.site is None:
            return problem or Verdict("needs", e, f"Which settlement did {self._name(e.seat)} upgrade?", "site", sites)
        if e.site >= 54 or s.owners[e.site] != e.seat or s.buildings[e.site] != 1:
            return Verdict("impossible", e, f"{self._name(e.seat)} has no settlement there")
        if e.site not in sites:
            return Verdict("impossible", e, f"{self._name(e.seat)} has no cities left")
        return problem or self._afford(e, CITY)

    def _check_buy(self, e: Event) -> Verdict | None:
        problem = self._acting(e)
        if problem and problem.status == "impossible":
            return problem
        if not self.state.dev_deck:
            return Verdict("impossible", e, "No development cards are left")
        problem = problem or self._afford(e, CARD)
        if e.seat == self.me and e.card is None and not problem:
            return Verdict("needs", e, "Which card did you draw?", "card", list(range(5)))
        return problem

    def _playing(self, e: Event) -> Verdict | None:
        s, card = self.state, PLAYS[e.kind]
        e.seat = s.turn_player if e.seat is None else e.seat
        if s.phase not in (Phase.PRE_ROLL, Phase.MAIN) or any(self.now.pending):
            return Verdict("impossible", e, "Something else has to be finished first")
        cards, who = s.dev_cards[e.seat], self._name(e.seat)
        if not sum(cards):
            return Verdict("impossible", e, f"{who} has no development card")
        if e.seat != s.turn_player:
            return Verdict("doubt", e, f"It is {self._name(s.turn_player)}'s turn, not {who}'s")
        if s.dev_played:
            return Verdict("doubt", e, f"{who} already played a card this turn")
        if e.seat == self.me:
            if cards[card] <= s.bought_this_turn[card]:
                return Verdict("doubt", e, f"You have no {CARDS[card]} to play" if not cards[card] else
                               "You bought that card this turn")
        elif sum(cards) <= sum(s.bought_this_turn):
            return Verdict("doubt", e, f"{who} bought that card this turn")
        return None

    def _check_knight(self, e: Event) -> Verdict | None:
        return self._playing(e)

    def _check_road_building(self, e: Event) -> Verdict | None:
        return self._playing(e)

    def _check_plenty(self, e: Event) -> Verdict | None:
        problem = self._playing(e)
        if problem and problem.status == "impossible":
            return problem
        if not e.cards or not sum(e.cards):
            return problem or Verdict("needs", e, f"Which two cards did {self._name(e.seat)} take?", "cards")
        if sum(e.cards) != 2:
            return Verdict("doubt", e, "Year of Plenty takes two cards")
        return problem

    def _check_monopoly(self, e: Event) -> Verdict | None:
        problem = self._playing(e)
        if problem and problem.status == "impossible":
            return problem
        if e.resource is None:
            return problem or Verdict("needs", e, "Which resource?", "resource", list(range(5)))
        if e.amounts is not None and (len(e.amounts) != len(self.names) or min(e.amounts) < 0 or max(e.amounts) > 19):
            return Verdict("impossible", e, "Give one count per player")
        if e.amounts is None and not problem:
            counts = self.belief.hands[:, :, e.resource]
            if (counts != counts[0]).any():
                return Verdict("needs", e, f"How many {RESOURCES[e.resource]} did everyone hand over?", "amounts",
                               self.belief.best()[:, e.resource].tolist())
        return problem

    def _check_robber(self, e: Event) -> Verdict | None:
        s = self.state
        e.seat = s.turn_player if e.seat is None else e.seat
        implied: list[Event] = []
        problem = None
        if s.phase in SETUP:
            return Verdict("impossible", e, "The first settlements and roads come first")
        if self.now.pending[self.me]:
            return Verdict("impossible", e, f"{self._name(self.me)} still has to discard {self.now.pending[self.me]} cards")
        if any(self.now.pending):
            implied = [Event(kind="discard", seat=q, implied=True, source=e.source)
                       for q, n in enumerate(self.now.pending) if n]
        elif s.phase != Phase.ROBBER:
            knight = Event(kind="knight", seat=e.seat, implied=True, source=e.source)
            verdict = self._playing(knight)
            if verdict:
                problem = Verdict("doubt", e, f"The robber moved without a 7 or a knight. {verdict.reason}")
            else:
                implied = [knight]
                problem = Verdict("doubt", e, f"Did {self._name(e.seat)} play a knight?")
        if e.seat != s.turn_player and not problem:
            problem = Verdict("doubt", e, f"{self._name(s.turn_player)} moves the robber now")
        if e.tile is None:
            return problem or Verdict("needs", e, "Where did the robber go?", "tile",
                                      [t for t in range(19) if t != s.robber], implied=implied)
        if e.tile == s.robber:
            return Verdict("impossible", e, "The robber has to move to another tile")
        if s.phase == Phase.ROBBER or not any(self.now.pending):
            victims = self.victims(e.tile, e.seat)
        else:
            victims = sorted({s.owners[v] for v in TILE_VERTICES[e.tile]} - {-1, e.seat})
        if e.victim is None and victims:
            if len(victims) > 1:
                return Verdict("needs", e, f"Who did {self._name(e.seat)} steal from?", "victim", victims, implied=implied)
            e.victim = victims[0]
        elif e.victim is not None and e.victim >= 0 and e.victim not in victims:
            who = self._name(e.victim) if e.victim < len(self.names) else "Nobody"
            return Verdict("impossible", e, f"{who} has nothing to steal there")
        elif e.victim == -1 and victims and not problem:
            problem = Verdict("doubt", e, f"{self._name(e.seat)} could steal from {self._name(victims[0])}")
        if e.victim is not None and e.victim >= 0 and e.card is None and self.me in (e.seat, e.victim):
            hand = self.belief.best()[self.me]
            # Cards the victim cannot hold are not worth a button, unless the count went wrong.
            likely = [r for r in range(5) if self.belief.affords(e.victim, [int(q == r) for q in range(5)])]
            kinds = [r for r in range(5) if hand[r]] if e.victim == self.me else likely or list(range(5))
            if len(kinds) > 1:
                return Verdict("needs", e, "Which card did you " + ("lose?" if e.victim == self.me else "get?"),
                               "card", kinds, implied=implied)
            e.card = kinds[0]
        if e.card is not None and e.victim is not None and e.victim >= 0 and not problem:
            held = [int(r == e.card) for r in range(5)]
            if self.belief.affords(e.victim, held) == 0 and not self.belief.sampled:
                problem = Verdict("doubt", e, f"{self._name(e.victim)} should not have any {RESOURCES[e.card]}")
        if problem:
            problem.implied = implied
            return problem
        return Verdict("ok", e, implied=implied)

    def _check_discard(self, e: Event) -> Verdict | None:
        owed = self.now.pending
        if e.seat is None:
            waiting = [q for q, n in enumerate(owed) if n]
            if len(waiting) > 1:
                return Verdict("needs", e, "Who discarded?", "seat", waiting)
            e.seat = waiting[0] if waiting else self.state.turn_player
        who, need = self._name(e.seat), owed[e.seat]
        if not need:
            return Verdict("impossible", e, f"{who} does not have to discard")
        if e.cards is None:
            if e.seat == self.me:
                return Verdict("needs", e, f"Which {need} cards did you discard?", "cards")
            return None
        if sum(e.cards) != need:
            return Verdict("doubt", e, f"{who} has to discard {need} cards")
        return self._afford(e, e.cards)

    def _check_trade(self, e: Event) -> Verdict | None:
        problem = self._acting(e) if e.seat in (None, self.state.turn_player) else None
        s = self.state
        if problem and problem.status == "impossible":
            return problem
        if e.give is None or e.take is None or not sum(e.give) + sum(e.take):
            return problem or Verdict("needs", e, "Which cards changed hands?", "cards")
        if e.partner is None:
            others = [q for q in range(len(self.names)) if q != e.seat and self.belief.affords(q, e.take) > 0]
            if len(others) != 1:
                return problem or Verdict("needs", e, f"Who traded with {self._name(e.seat)}?", "partner",
                                          others or [q for q in range(len(self.names)) if q != e.seat])
            e.partner = others[0]
        if e.partner == e.seat or e.partner >= len(self.names):
            return Verdict("impossible", e, "A trade needs two players")
        if s.turn_player not in (e.seat, e.partner):
            return Verdict("doubt", e, f"Only {self._name(s.turn_player)} can trade now")
        if problem or s.phase != Phase.MAIN:
            return problem or Verdict("doubt", e, "Trades come after the roll")
        if not sum(e.give) or not sum(e.take):
            return Verdict("doubt", e, "Both players have to give something")
        return self._afford(e, e.give) or self._afford(e.model_copy(update=dict(seat=e.partner)), e.take) and Verdict(
            "doubt", e, f"{self._name(e.partner)} should not have {bundle_text(e.take)}")

    def _check_bank(self, e: Event) -> Verdict | None:
        problem = self._acting(e)
        if problem and problem.status == "impossible":
            return problem
        if not e.give or not e.take or not sum(e.give) or not sum(e.take):
            return problem or Verdict("needs", e, "Which cards went to the bank?", "cards")
        rates = self.state.trade_rates[e.seat]
        if any(n % rate for n, rate in zip(e.give, rates)) or sum(
                n // rate for n, rate in zip(e.give, rates)) != sum(e.take):
            kind = next(r for r, n in enumerate(e.give) if n)
            return Verdict("doubt", e, f"{self._name(e.seat)} pays {rates[kind]} {RESOURCES[kind]} for one card")
        return problem or self._afford(e, e.give)

    def _check_offer(self, e: Event) -> Verdict | None:
        s = self.state
        e.seat = s.turn_player if e.seat is None else e.seat
        e.give, e.take = e.give or [0] * 5, e.take or [0] * 5
        if s.phase != Phase.MAIN:
            return Verdict("impossible", e, "Trades come after the roll")
        if not sum(e.give) + sum(e.take):
            return Verdict("needs", e, "Which cards?", "cards")
        if e.partner == e.seat:
            return Verdict("impossible", e, "A trade needs two players")
        return None

    def _reply(self, e: Event) -> Verdict | None:
        offer = self.now.offer
        if offer is None:
            return Verdict("impossible", e, "Nobody has made an offer")
        if e.seat is None:
            e.seat = offer.to if offer.to is not None else (
                self.state.turn_player if offer.seat != self.state.turn_player else None)
        if e.seat is None:
            return Verdict("needs", e, "Who answered?", "seat", [q for q in range(len(self.names)) if q != offer.seat])
        return Verdict("impossible", e, "A trade needs two players") if e.seat == offer.seat else None

    _check_accept = _reply

    def _check_decline(self, e: Event) -> Verdict | None:
        offer = self.now.offer
        if offer is not None and e.source == "manual" and e.seat == offer.seat:
            e.partner = e.seat  # Entered for the proposer: nobody took the offer.
            return None
        return self._reply(e)

    def _check_end(self, e: Event) -> Verdict | None:
        s = self.state
        if s.phase == Phase.FREE_ROAD:
            e.seat = s.turn_player if e.seat is None else e.seat
            return Verdict("doubt", e, "A free road is still to be placed")
        problem = self._acting(e)
        return problem

    def _check_recount(self, e: Event) -> Verdict | None:
        e.seat = self.state.turn_player if e.seat is None else e.seat
        if e.cards is None and e.total is None:
            return Verdict("needs", e, f"How many cards does {self._name(e.seat)} hold?", "total")
        others = np.delete(self.belief.hands, e.seat, axis=1).sum(1)
        if e.cards is not None and not (others + np.array(e.cards) <= 19).all(1).any():
            return Verdict("impossible", e, "There are only 19 cards of each resource")
        return None

    def _check_win(self, e: Event) -> Verdict | None:
        e.seat = self.state.turn_player if e.seat is None else e.seat
        s = self.state
        most = s.visible_vp(e.seat) + (s.dev_cards[e.seat][4] if e.seat == self.me else sum(s.dev_cards[e.seat]))
        return Verdict("doubt", e, f"{self._name(e.seat)} can have {most} points at most") if most < 10 else None

    # ---- Changing ---------------------------------------------------------------------------------------------

    def add(self, event: Event, force: bool = False) -> list[Event]:
        """Record an event and what it implies, or raise ``Rejected`` with the question to ask."""
        verdict = self.check(event)
        if verdict.status in ("needs", "impossible") or (verdict.status == "doubt" and not force):
            raise Rejected(verdict)
        added = [e.model_copy(update=dict(time=event.time)) for e in verdict.implied]
        added.append(verdict.event.model_copy(update=dict(forced=verdict.status == "doubt")))
        self.redo_stack.clear()
        for e in added:
            self._record(e)
        return added

    def _record(self, e: Event) -> None:
        self._before.append(self.now.copy())
        try:
            getattr(self, "_do_" + e.kind)(e)
        except Exception:
            self.now = self._before.pop()
            raise
        if e.kind in MOVES_ON and e.seat == self.state.turn_player:
            self.now.offer = None  # Whoever builds or plays a card has stopped waiting for answers.
        self.log.append(e)

    def undo(self) -> list[Event]:
        """Take back the last entry together with everything it implied."""
        if not self.log:
            return []
        gone = [self._pop()]
        while self.log and self.log[-1].implied:
            gone.insert(0, self._pop())
        self.redo_stack.append(gone)
        return gone

    def _pop(self) -> Event:
        self.now = self._before.pop()
        return self.log.pop()

    def redo(self) -> list[Event]:
        if not self.redo_stack:
            return []
        back = self.redo_stack.pop()
        for e in back:
            self._record(e)
        return back

    def correct(self, index: int, event: Event | None) -> list[int]:
        """Replace or delete an earlier entry and replay the rest.

        Later entries that no longer fit are kept where the pieces allow it. Their indices are returned for review.
        Entries that cannot be replayed at all raise ``Rejected`` and leave the game as it was.
        """
        if not 0 <= index < len(self.log):
            raise IndexError("No such entry")
        saved = self.now, self.log.copy(), self._before.copy()
        rest = self.log[index + 1:]
        if self.log[index].kind == "roll" and self.log[index].total == 7 and (event is None or event.total != 7):
            # Without the seven nobody discarded or moved the robber.
            while rest and rest[0].kind in ("discard", "robber"):
                rest = rest[1:]
        self.now, self.log, self._before = self._before[index], self.log[:index], self._before[:index]
        review: list[int] = []
        try:
            for i, e in enumerate(([event] if event else []) + rest):
                verdict = self.check(e.model_copy(update=dict(implied=False)))
                if verdict.status in ("needs", "impossible"):
                    raise Rejected(Verdict("impossible", e, f"“{self.describe(e)}” would no longer fit: {verdict.reason}"))
                if verdict.status == "doubt" and not e.forced:
                    review.append(len(self.log))
                self._record(verdict.event.model_copy(update=dict(
                    implied=e.implied, forced=e.forced or verdict.status == "doubt")))
        except Exception:
            self.now, self.log, self._before = saved
            raise
        self.redo_stack.clear()
        return review

    def _pay(self, seat: int, cost: list[int] | tuple[int, ...]) -> None:
        self.belief.require(seat, cost, self.me, self.rng())
        self.belief.move(seat, [-n for n in cost])

    def _finish(self, seat: int) -> None:
        s = self.state
        if seat == s.turn_player and self.points(seat) >= 10 and s.phase not in SETUP:
            s.phase, s.winner = Phase.OVER, seat

    def _do_roll(self, e: Event) -> None:
        s = self.state
        s.dice_roll, s.offers, self.now.offer = e.total, (), None
        s.current_player = s.turn_player = e.seat
        if e.total == 7:
            self.now.pending = [n // 2 if n > 7 else 0 for n in self.belief.totals()]
            s.phase = Phase.DISCARD if any(self.now.pending) else Phase.ROBBER
            return
        demand = np.zeros((len(self.names), 5), int)
        for tile in self.board.roll_tiles[e.total]:
            if tile != s.robber:
                for v in TILE_VERTICES[tile]:
                    if s.owners[v] >= 0:
                        demand[s.owners[v], self.board.resources[tile]] += s.buildings[v]
        self.belief.produce(demand)
        s.phase = Phase.MAIN

    def _do_road(self, e: Event) -> None:
        s = self.state
        if s.phase not in (Phase.SETUP_ROAD, Phase.FREE_ROAD):
            self._pay(e.seat, ROAD)
        s.roads[e.site] = e.seat
        BoardIndex(s).update_roads(s, e.seat)
        if s.phase == Phase.SETUP_ROAD:
            s.setup_index += 1
            s.setup_vertex = -1
            n, i = s.num_players, s.setup_index
            if i == 2 * n:
                s.phase, s.turn = Phase.PRE_ROLL, 1
            else:
                s.phase = Phase.SETUP_SETTLEMENT
                s.turn_player = s.current_player = i if i < n else 2 * n - i - 1
        elif s.phase == Phase.FREE_ROAD:
            s.free_roads -= 1
            if not s.free_roads or not self.road_sites(e.seat):
                s.free_roads, s.phase = 0, Phase.MAIN if s.dice_roll else Phase.PRE_ROLL
        self._finish(s.turn_player)

    def _do_settlement(self, e: Event) -> None:
        s = self.state
        first = s.phase == Phase.SETUP_SETTLEMENT
        if not first:
            self._pay(e.seat, SETTLEMENT)
        s.owners[e.site], s.buildings[e.site] = e.seat, 1
        self._port(s, e.seat, e.site)
        if first:
            if s.setup_index >= s.num_players:
                gain = [0] * 5
                for t in VERTEX_TILES[e.site]:
                    if self.board.resources[t] != DESERT:
                        gain[self.board.resources[t]] += 1
                self.belief.move(e.seat, gain)
            s.phase, s.setup_vertex = Phase.SETUP_ROAD, e.site
            return
        # The new building may cut a rival's road.
        index = BoardIndex(s)
        for seat in range(s.num_players):
            index.update_roads(s, seat)
        self._finish(e.seat)

    def _do_city(self, e: Event) -> None:
        self._pay(e.seat, CITY)
        self.state.buildings[e.site] = 2
        self._finish(e.seat)

    def _do_buy(self, e: Event) -> None:
        s, card = self.state, (e.card if e.seat == self.me and e.card is not None else 0)
        self._pay(e.seat, CARD)
        s.dev_deck.pop()
        s.dev_cards[e.seat][card] += 1
        s.bought_this_turn[card] += 1
        self._finish(e.seat)

    def _spend(self, e: Event) -> None:
        s, card = self.state, PLAYS[e.kind]
        cards = s.dev_cards[e.seat]
        if not cards[card]:  # A rival's card, or one of ours that was entered as something else.
            card = next(c for c, n in enumerate(cards) if n)
        cards[card] -= 1
        s.dev_played = True

    def _do_knight(self, e: Event) -> None:
        s = self.state
        self._spend(e)
        s.knights[e.seat] += 1
        s.largest_army = holder(s.knights, s.largest_army, 3)
        s.phase = Phase.ROBBER
        self._finish(e.seat)

    def _do_road_building(self, e: Event) -> None:
        s = self.state
        self._spend(e)
        s.free_roads = min(2, 15 - s.roads.count(e.seat))
        if s.free_roads and self.road_sites(e.seat):
            s.phase = Phase.FREE_ROAD

    def _do_plenty(self, e: Event) -> None:
        self._spend(e)
        self.belief.move(e.seat, e.cards)

    def _do_monopoly(self, e: Event) -> None:
        self._spend(e)
        self.belief.monopoly(e.seat, e.resource, e.amounts, self.rng())

    def _do_robber(self, e: Event) -> None:
        s = self.state
        s.robber = e.tile
        if e.victim is not None and e.victim >= 0:
            held = [int(r == e.card) for r in range(5)]
            if e.card is not None:
                self.belief.require(e.victim, held, self.me, self.rng())
            self.belief.steal(e.seat, e.victim, e.card, self.rng())
        if s.phase == Phase.ROBBER:
            s.phase = Phase.MAIN if s.dice_roll else Phase.PRE_ROLL

    def _do_discard(self, e: Event) -> None:
        if e.cards is None:
            self.belief.discard(e.seat, self.now.pending[e.seat], self.rng())
        else:
            self._pay(e.seat, e.cards)
        self.now.pending[e.seat] = 0
        if not any(self.now.pending):
            self.state.phase = Phase.ROBBER

    def _do_trade(self, e: Event) -> None:
        self._pay(e.seat, e.give)
        self._pay(e.partner, e.take)
        self.belief.move(e.seat, e.take)
        self.belief.move(e.partner, e.give)
        self.now.offer = None

    def _do_bank(self, e: Event) -> None:
        self._pay(e.seat, e.give)
        self.belief.move(e.seat, e.take)

    def _do_offer(self, e: Event) -> None:
        self.now.offer = Offer(e.seat, e.give, e.take, e.partner, {})
        code = self.offer_code()
        if e.seat == self.state.turn_player and code is not None:  # Remembered for the turn, so the advice does not repeat it.
            self.state.offers = (*self.state.offers, code)[-A.MAX_OFFERS:]

    def _do_accept(self, e: Event) -> None:
        self.now.offer.replies[e.seat] = True

    def _do_decline(self, e: Event) -> None:
        if e.seat == self.now.offer.seat:
            self.now.offer = None
            return
        self.now.offer.replies[e.seat] = False
        others = {self.now.offer.to} if self.now.offer.to is not None else set(range(len(self.names))) - {self.now.offer.seat}
        if others <= {q for q, yes in self.now.offer.replies.items() if not yes}:
            self.now.offer = None

    def _do_end(self, e: Event) -> None:
        s = self.state
        s.turn += 1
        s.turn_player = s.current_player = self.next_seat
        s.dice_roll, s.free_roads, s.offers = 0, 0, ()
        s.dev_played, s.bought_this_turn = False, [0] * 5
        s.phase, self.now.offer, self.now.pending = Phase.PRE_ROLL, None, [0] * len(self.names)
        self._finish(s.turn_player)

    def _do_recount(self, e: Event) -> None:
        self.belief.recount(e.seat, e.cards, e.total, self.rng())

    def _do_win(self, e: Event) -> None:
        self.state.phase, self.state.winner = Phase.OVER, e.seat

    # ---- Words ------------------------------------------------------------------------------------------------

    def place(self, tile: int) -> str:
        r = self.board.resources[tile]
        return "the desert" if r == DESERT else f"the {self.board.numbers[tile]} {RESOURCES[r]}"

    def spot(self, vertices: tuple[int, ...]) -> str:
        tiles = set.intersection(*(set(VERTEX_TILES[v]) for v in vertices))
        return ", ".join(self.place(t).removeprefix("the ") for t in sorted(tiles)) or "the coast"

    def describe(self, e: Event) -> str:
        who = self._name(e.seat) if e.seat is not None else "Someone"
        other = self._name(e.partner) if e.partner is not None else ""
        match e.kind:
            case "roll":
                return f"{who} rolled {e.total}" if e.total else f"{who} rolled"
            case "road" | "settlement" | "city":
                where = "" if e.site is None else " at " + self.spot(EDGE_VERTICES[e.site] if e.kind == "road" else (e.site,))
                return f"{who} built a {e.kind}{where}"
            case "buy":
                return f"{who} bought a development card" + (f" ({CARDS[e.card]})" if e.card is not None else "")
            case "knight":
                return f"{who} played a knight"
            case "road_building":
                return f"{who} played road building"
            case "plenty":
                return f"{who} played year of plenty for {bundle_text(e.cards)}"
            case "monopoly":
                return f"{who} played monopoly" + (f" on {RESOURCES[e.resource]}" if e.resource is not None else "")
            case "robber":
                text = f"{who} moved the robber" + (f" to {self.place(e.tile)}" if e.tile is not None else "")
                if e.victim is not None and e.victim >= 0:
                    text += f" and stole {RESOURCES[e.card] if e.card is not None else 'a card'} from {self._name(e.victim)}"
                return text
            case "discard":
                return f"{who} discarded " + (bundle_text(e.cards) if e.cards else "half their cards")
            case "trade":
                return f"{who} gave {other or 'someone'} {bundle_text(e.give)} for {bundle_text(e.take)}"
            case "bank":
                return f"{who} traded {bundle_text(e.give)} for {bundle_text(e.take)} with the bank"
            case "offer":
                gives, wants = bundle_text(e.give), bundle_text(e.take)
                target = f" {other}" if other else ""
                if not any(e.give or []):
                    return f"{who} asked{target} for {wants}"
                return f"{who} offered{target} {gives}" + (f" for {wants}" if any(e.take or []) else "")
            case "decline" if e.partner is not None and e.partner == e.seat:
                return f"Nobody took {who}'s offer"
            case "accept" | "decline":
                return f"{who} said " + ("yes" if e.kind == "accept" else "no")
            case "end":
                return f"{who} ended the turn"
            case "recount":
                return f"{who} counted " + (bundle_text(e.cards) if e.cards is not None else f"{e.total} cards")
            case "win":
                return f"{who} won"
        raise ValueError(e.kind)

    # ---- Saving -----------------------------------------------------------------------------------------------

    def save(self) -> dict:
        return dict(version=1, start=self.start.model_dump(), log=[e.model_dump(exclude_defaults=True) for e in self.log])

    @classmethod
    def load(cls, data: dict) -> Tracker:
        if data.get("version") != 1:
            raise ValueError("Unknown table file")
        tracker = cls(Start(**data["start"]))
        for row in data["log"]:
            tracker._record(Event(**row))
        return tracker
