"""From one picture of a drawn game to a position that Catan AI can judge.

Every picture stands alone: the board, the panels and the viewer's own cards say all that is public. Nothing is clicked, sent to
the game or kept.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha1

import numpy as np

from catan.engine import Phase
from catan.engine.game import holder
from catan.engine import actions
from catan.engine.board import DESERT, EDGE_VERTICES, TILE_VERTICES, TILE_XY, VERTEX_TILES, VERTEX_XY

from . import panels, screen, screen_log
from .events import Event
from .follow import Watch
from .recall import Table
from .tracker import Island, Offer, Position, Rejected, Start, Tracker

NAMES = dict(black="Black", red="Red", blue="Blue", green="Green", orange="Orange", white="White", purple="Purple")


class Unclear(ValueError):
    """The picture shows no position that can be judged. The message says why."""


@dataclass
class Layout:
    """Where things are in the picture, in pixels. Corners, tiles and edges count as on the engine's board."""

    side: float  # Of a tile.
    origin: tuple[float, float]  # Where (0, 0) of VERTEX_XY and TILE_XY lies.
    own: tuple[float, float, float]  # The viewer's row: left edge, middle and width of its purple card.
    left: float  # Where the panels begin.
    hand: dict[int, tuple[float, float]]  # Right and top edge of each pile of cards. 5: development cards.
    dice: tuple[int, int, int, int] | None

    def at(self, xy: tuple[float, float]) -> tuple[float, float]:
        return self.origin[0] + xy[0] * self.side * 3 ** .5 / 2, self.origin[1] + xy[1] * self.side / 2


def _layout(found: screen.Screen, side: panels.Panels) -> Layout:
    first = min(found.land, key=lambda c: (c[1], c[0]))
    shift = first[0] - TILE_XY[0][0], first[1] - TILE_XY[0][1]
    return Layout(found.side, found.at(*shift), side.own, side.own[0] - 4.6 * side.own[2], side.spots, found.dice_box)


@dataclass
class Sight:
    tracker: Tracker
    colors: list[str]
    hand: list[int]
    dev_cards: int
    dice: tuple[int, int] | None
    cities: dict[int, str]  # Corner and color.
    notes: list[str] = field(default_factory=list)
    rolled: bool | None = True  # None: nobody saw whether the viewer rolled this turn.
    moment: str = ""
    layout: Layout | None = None
    held: list[int] = field(default_factory=lambda: [0] * 5)  # The viewer's development cards, as far as they are known.
    asking: bool = False  # The viewer's own offer is the newest line of the log.

    def ahead(self) -> Tracker | None:
        """The same position as if it were the viewer's turn now, to plan the next one."""
        start, position = self.tracker.start, self.tracker.start.position
        if position is None or position.turn_player == start.me or self.tracker.over:
            return None
        after = Tracker(start.model_copy(update=dict(position=position.model_copy(update=dict(turn_player=start.me, rolled=True)))))
        after.now.belief = self.tracker.belief.copy()
        return after

    @property
    def look(self) -> str:
        """What the picture itself shows. Two equal looks in a row mean that nothing is moving."""
        return sha1(repr((self.tracker.start.model_dump(exclude={"position": {"rolled"}}), self.dice, str(self.tracker.now.offer))
                         ).encode()).hexdigest()[:16]

    @property
    def key(self) -> str:
        t = self.tracker
        parts = (t.start.model_dump_json(), [e.model_dump(exclude={"time"}) for e in t.log], t.state.phase.name, t.now.pending, str(t.now.offer),
                 self.rolled, t.state.offers, t.state.dev_played, t.state.bought_this_turn)
        return sha1(repr(parts).encode()).hexdigest()[:16]


def _complete(cards: list[int | None], total: int) -> None:
    """One count that could not be read follows from the total."""
    if cards.count(None) == 1 and 0 <= (rest := total - sum(c or 0 for c in cards)) <= 19:
        cards[cards.index(None)] = rest


def _behind_the_robber(board: dict) -> int | None:
    """The corner whose building the robber partly covers. The part that makes it a city cannot be seen there."""
    x, y = TILE_XY[board["robber"]]
    corner = next(v for v in TILE_VERTICES[board["robber"]] if tuple(VERTEX_XY[v]) == (x - 1, y - 1))
    return corner if corner in board["towns"] and corner not in board["cities"] else None


def _pays(tracker: Tracker, roll: tuple[int, int] | None) -> np.ndarray | None:
    """The cards of each kind that a roll brings every seat."""
    if roll is None or sum(roll) == 7:
        return None
    s, out = tracker.state, np.zeros((len(tracker.names), 5), int)
    for t in s.board.roll_tiles[sum(roll)]:
        if t != s.robber:
            for v in TILE_VERTICES[t]:
                if s.owners[v] >= 0:
                    out[s.owners[v], s.board.resources[t]] += s.buildings[v]
    return out


def _codes(swaps: list) -> tuple[int, ...]:
    """The viewer's offers in the engine's words, which only know one kind of card for another."""
    out = []
    for swap in swaps:
        kinds = [[(r, n) for r, n in enumerate(side) if n] for side in swap]
        if all(len(k) == 1 and k[0][1] <= 2 for k in kinds) and kinds[0][0][0] != kinds[1][0][0]:
            out.append(actions.encode(actions.Action(actions.ActionType.OFFER, *(k[0][0] + 5 * (k[0][1] - 1) for k in kinds))))
    return tuple(out[-actions.MAX_OFFERS:])


def _offer(found: tuple[str, list[int], list[int]] | None, colors: list[str], playing: int, counts: list[int],
           said: tuple[list[int], list[int]] | None) -> Offer | None:
    """A trade that somebody offers the viewer: what the viewer entered, or the newest line of the log."""
    me = len(colors) - 1
    if said:
        seat = playing if playing != me else max(range(me), key=lambda q: counts[q])
        return Offer(seat, said[0], said[1], None if playing != me else me, {})
    if found is None or found[0] == colors[me]:
        return None
    seat = colors.index(found[0])
    if playing not in (seat, me) or sum(found[1]) > counts[seat]:
        return None
    return Offer(seat, found[1], found[2], None if playing == seat else me, {})


def see(image: np.ndarray, now: str = "auto", dev_cards: list[int] | None = None, before: Sight | None = None,
        watch: Watch | None = None, offer: tuple[list[int], list[int]] | None = None) -> Sight:
    """The position in a picture (height x width x RGB).

    ``watch`` has followed the earlier pictures and knows how far the turn is. ``now`` is the viewer's own word on that, and
    ``offer`` a trade that somebody offers: the cards the viewer would get and those they would give. ``before`` is an earlier look
    at the same game. It only tells whether a building behind the robber is a city.
    """
    watch = watch or Watch()
    found = screen.read(image)
    if found is None:
        raise Unclear("I cannot see a board. Share the window with the game, and make it large.")
    board = screen.standard(found)
    if board is None:
        raise Unclear("I need the whole island in the picture. Only the normal map with 19 tiles works.")
    board = watch.island(board)
    watch.dice(board["dice"])
    if any((n == 0) != (r == DESERT) for n, r in zip(board["numbers"], board["resources"])):
        raise Unclear("Something covers a number on the island.")
    side = panels.read(image, found.at(2, 12)[0])
    if side is None or not 2 <= len(side.seats) <= 4:
        raise Unclear("I cannot see the players' panels beside the board.")
    colors = [seat.color for seat in side.seats]
    used = {*board["towns"].values(), *board["roads"].values()}
    if colors.count(None) == 1 and len(rest := used - set(colors)) == 1:
        colors[colors.index(None)] = rest.pop()
    if None in colors or len(set(colors)) < len(colors) or used - set(colors):
        raise Unclear("I cannot match the pieces with the players' colors.")
    playing = [i for i, seat in enumerate(side.seats) if seat.playing]
    if len(playing) != 1:
        raise Unclear("I cannot see whose turn it is.")
    n = len(colors)
    opening = not board["cities"] and (len(board["towns"]) < 2 * n or len(board["roads"]) < 2 * n)
    player = colors[playing[0]]
    last = colors.index(watch.player) if watch.player in colors else None
    watch.turn(player, opening, last is None or (last + 1) % n == playing[0])
    counts = [seat.cards for seat in side.seats]
    devs = [seat.dev_cards for seat in side.seats]
    if counts[-1] is not None:
        _complete(side.hand, counts[-1])
    if None in counts or None in devs or None in side.hand or sum(side.hand) != counts[-1]:
        raise Unclear("Waiting until all cards can be seen.")
    if board["robber"] is None:
        raise Unclear("I cannot find the robber.")
    try:
        island = Island(resources=board["resources"], numbers=board["numbers"], harbors=list(board["harbors"].values()),
                        harbor_edges=list(board["harbors"]))
    except ValueError:
        raise Unclear("I cannot read the harbors.")
    notes = []
    if (hidden := _behind_the_robber(board)) is not None:
        color = board["towns"][hidden]
        if before and before.tracker.start.island == island and before.cities.get(hidden) == color:
            board["cities"].add(hidden)  # A city stays a city.
        else:
            notes.append(f"The robber covers part of {NAMES[color]}'s building. I count it as a settlement.")
    if len(board["harbors"]) < 9:
        notes.append("I cannot see all nine harbors.")
    if island.warnings():
        notes.append("The island looks unusual: " + "; ".join(island.warnings()) + ".")
    towns = {v: colors.index(c) for v, c in board["towns"].items()}
    roads = {e: colors.index(c) for e, c in board["roads"].items()}
    if opening:
        tracker = _opening(island, colors, towns, roads, playing[0], counts, side.hand)
        colors = tracker.start.colors
        return Sight(tracker, colors, side.hand, 0, None, {}, notes, moment=watch.moment, layout=_layout(found, side))
    bank = side.bank[:5]
    _complete(bank, 95 - sum(counts))
    if None in bank or sum(bank) + sum(counts) != 95:
        bank = None
        notes.append("I could not read the bank, so the others' cards are less certain.")
    if any(seat.knights is None for seat in side.seats):
        notes.append("I could not read every player's knights.")
    knights = [seat.knights or 0 for seat in side.seats]
    watch.table(counts, sum(c == player for c in [*board["towns"].values(), *board["roads"].values()]) + sum(
        board["towns"][v] == player for v in board["cities"]), devs[playing[0]],
                {c: seat.knights for c, seat in zip(colors, side.seats) if seat.knights is not None}, board["robber"])
    watch.say(dict(main=True, roll=False).get(now))
    me = n - 1
    watch.cards(side.hand)
    held, new = watch.held(dev_cards, devs[-1], knights[-1], playing[0] == me)
    mine = held.copy()
    if sum(held) < devs[-1]:
        notes.append("Say below which development cards you hold.")
        mine[4] = min(5, mine[4] + devs[-1] - sum(held))  # Nothing that could be played.
        devs[-1] = sum(mine)
    deck = side.bank[5]
    played = 0 if deck is None else min(6, max(0, 25 - deck - sum(devs) - sum(knights)))
    try:
        start = Start(island=island, players=[NAMES[c] for c in colors], colors=colors, me=n - 1, position=Position(
            owners=[towns.get(v, -1) for v in range(54)],
            buildings=[0 if v not in towns else 2 if v in board["cities"] else 1 for v in range(54)],
            roads=[roads.get(e, -1) for e in range(72)], robber=board["robber"], counts=counts, hand=side.hand, dev_counts=devs,
            dev_cards=mine, knights=knights, dev_played=played, bank=bank, turn_player=playing[0], rolled=watch.rolled is not False,
            dice=sum(board["dice"] or (3, 3))))
        tracker = Tracker(start)
    except ValueError as error:
        raise Unclear("That does not add up yet: " + str(error).split("Value error, ")[-1].split(" [type")[0])
    state = tracker.state
    if before and before.tracker.start.island == island and before.colors == colors:
        # Whoever was first keeps the card while others only draw level.
        old = before.tracker.state
        state.largest_army = start.position.largest_army = holder(state.knights, old.largest_army, 3)
        state.longest_road = start.position.longest_road = holder(state.road_lengths, old.longest_road, 5)
    said = screen_log.offer(image, *side.corner, colors)
    asking = said is not None and said[0] == player == colors[me] and watch.rolled is not False
    watch.logged(said[1:] if asking else None)
    if bank is not None and watch.rolled is not None:
        roll = watch.roll and (watch.turns, watch.roll)
        showed = (playing[0], said[1]) if said and said[0] == player != colors[me] and sum(said[1]) <= counts[playing[0]] else None
        tracker.now.belief = watch.recall.update(Table(counts, bank, side.hand, watch.turns, roll or watch.recall.table and watch.recall.table.roll),
                                                 tracker.belief, _pays(tracker, watch.roll), playing[0], showed).copy()
    if playing[0] == me:
        state.offers, state.dev_played, state.bought_this_turn = _codes(watch.offers), watch.card_played, new
    if (now == "discard" or now == "auto" and watch.discard) and sum(side.hand) > 7:
        tracker.now.pending[n - 1] = sum(side.hand) // 2
    elif playing[0] == n - 1 and (now == "robber" or now == "auto" and watch.robber):
        tracker.state.phase = Phase.ROBBER
    elif offered := _offer(said, colors, playing[0], counts, offer):
        tracker.now.offer = offered
    return Sight(tracker, colors, side.hand, side.seats[-1].dev_cards or 0, board["dice"],
                 {v: board["towns"][v] for v in board["cities"]}, notes, watch.rolled, watch.moment, _layout(found, side), held, asking)


def _opening(island: Island, colors: list[str], towns: dict[int, int], roads: dict[int, int], playing: int, counts: list[int],
             hand: list[int]) -> Tracker:
    """The first two rounds, replayed in an order that fits. Who began follows from whose turn it is."""
    n, k = len(colors), len(towns)
    order = [*range(n), *reversed(range(n))]
    bare = [v for v in towns if not any(v in EDGE_VERTICES[e] and roads[e] == towns[v] for e in roads)]
    if len(roads) != k - len(bare) or len(bare) > 1:
        raise Unclear("Waiting for the opening to go on.")
    turn = order[k - 1 if bare else k]
    first = (playing - turn) % n
    seats = [(first + i) % n for i in range(n)]  # From the order of play to the panels.

    def paid(seat: int, v: int) -> bool:
        kinds = [island.resources[t] for t in VERTEX_TILES[v] if island.resources[t] != DESERT]
        return [kinds.count(r) for r in range(5)] == hand if seat == n - 1 else len(kinds) == counts[seat]

    waiting = {}
    for seat in range(n):
        own = [v for v in towns if towns[v] == seat]
        # The second settlement is the one that paid the cards in hand, or the one still without a road.
        own.sort(key=lambda v: (v in bare, paid(seat, v)))
        waiting[seat] = own
    tracker = Tracker(Start(island=island, players=[NAMES[colors[i]] for i in seats], colors=[colors[i] for i in seats],
                            me=seats.index(n - 1)))
    try:
        for i in range(k):
            seat = seats[order[i]]
            town = waiting[seat].pop(0)
            tracker.add(Event(kind="settlement", site=town))
            if town not in bare:
                tracker.add(Event(kind="road", site=next(e for e in roads if roads[e] == seat and town in EDGE_VERTICES[e])))
    except (Rejected, IndexError, StopIteration):
        raise Unclear("Waiting for the opening to go on.")
    return tracker
