"""What both connections to other people's bots share."""
from dataclasses import replace
from functools import lru_cache
from itertools import combinations
from math import sqrt
from pathlib import Path

from catan.bots import HeuristicBot
from catan.engine import Board
from catan.engine.board import EDGE_VERTICES, GENERIC, HARBOR_EDGES, TILE_XY, VERTEX_XY
from catan.rl import native
from catan.rl.offers import search_offers
from catan.rl.portable import PortableBot
from catan.rl.rollout import Leaves
from catan.server.policies import EXPERT

CHAMPION = Path(__file__).resolve().parents[2] / "checkpoints" / "v11a-offers" / "hard.npz"
MAX_TURNS = 500  # what our networks know; longer games stay at the last turn


def _turned(point: tuple[int, int], k: int) -> tuple[int, int]:
    """One of the 12 symmetries of the hexagon, on our integer lattice."""
    x, y = point
    a, b, c = 3 * x - y, -3 * x - y, 2 * y
    if k >= 6:
        a, b = b, a
    for _ in range(k % 6):
        a, b, c = -c, -a, -b
    return (a - b) // 6, c // 2


class Island:
    """Another engine's places in ours, turned so that the harbours lie where our networks have always seen them.

    tiles: name -> (point, our resource or -1, number); nodes: name -> point; ports: pair of node names -> our harbour kind.
    """

    def __init__(self, tiles: dict, nodes: dict, ports: dict):
        ours = {frozenset(EDGE_VERTICES[e]) for e in HARBOR_EDGES}
        for k in range(12):
            self.vertex = {n: VERTEX_XY.index(_turned(p, k)) for n, p in nodes.items()}
            if {frozenset(self.vertex[n] for n in pair) for pair in ports} == ours:
                break
        else:
            raise ValueError("The harbours fit in no direction")
        self.tile = {t: TILE_XY.index(_turned(p, k)) for t, (p, _, _) in tiles.items()}
        self.node = {v: n for n, v in self.vertex.items()}
        self.name = {i: t for t, i in self.tile.items()}
        self.edges = {frozenset(uv): e for e, uv in enumerate(EDGE_VERTICES)}
        kinds, numbers, rolls = [-1] * 19, [0] * 19, [[] for _ in range(13)]
        for t, (_, kind, number) in tiles.items():
            if kind >= 0:
                kinds[self.tile[t]], numbers[self.tile[t]] = kind, number
        for t, n in enumerate(numbers):
            if n:
                rolls[n].append(t)
        by_edge = {frozenset(self.vertex[n] for n in pair): kind for pair, kind in ports.items()}
        harbors = tuple(by_edge[frozenset(EDGE_VERTICES[e])] for e in HARBOR_EDGES)
        corner = [-1] * 54
        for e, kind in zip(HARBOR_EDGES, harbors):
            for v in EDGE_VERTICES[e]:
                corner[v] = kind
        self.board = Board(tuple(kinds), tuple(numbers), harbors, tuple(corner), tuple(map(tuple, rolls)))

    def build(self, state, seat: int, node, size: int) -> None:
        """Place a settlement (1) or city (2) with the trade rates its harbour gives."""
        v = self.vertex[node]
        state.owners[v], state.buildings[v] = seat, size
        port = self.board.vertex_harbor[v]
        if port == GENERIC:
            state.trade_rates[seat] = [min(3, rate) for rate in state.trade_rates[seat]]
        elif port != -1:
            state.trade_rates[seat][port] = 2


@lru_cache(None)
def brain(level: str, trades: bool = False, slot: int = 0):
    """The app's AI of this level. Two of them at one table need different slots, because a bot remembers what it has seen."""
    if level == "medium":
        return HeuristicBot()
    bot = PortableBot(CHAMPION, trades=trades)
    if level == "expert" and trades:
        if not native.ready(bot.planner):
            raise RuntimeError("Expert needs the compiled library to search for trades")
        search_offers(bot.trader)
        search = bot.trader.negotiator
        search.values = search.ask.values = Leaves(bot.model.values)  # the same values, sooner
    elif level == "expert":
        planner = bot.planner
        planner.config = planner.joint = replace(planner.config, **EXPERT)
    return bot


def fit_points(state, me: int) -> None:
    """Make room for every point card that seat ``me`` has not seen, where a rival may hold more than our rules allow.

    Our engine ends the game at 10 points, so our AI never guesses that a rival holds enough to have won. Elsewhere a point card
    may only count once it is played. Cards that rivals could not hold by our rules then move to the deck.
    """
    visible = state.public_view(me).visible_vp
    room = {i: max(0, 9 - visible[i]) for i in range(4) if i != me}
    short = 5 - state.dev_cards[me][4] - len(state.dev_deck) - sum(min(room[i], state.dev_cards[i][0]) for i in room)
    for i in sorted(room, key=lambda i: room[i] - state.dev_cards[i][0]):
        moved = min(short, state.dev_cards[i][0] - room[i])
        if moved > 0:
            state.dev_cards[i][0] -= moved
            state.dev_deck += [0] * moved
            short -= moved
    state.dev_deck += [0] * max(0, short)


def seatings(ours: int) -> list[tuple[int, ...]]:
    """Every way to seat this many of ours at a table of four."""
    return list(combinations(range(4), ours))


def wilson(wins: int, games: int) -> list[float]:
    p, z = wins / games, 1.96
    middle, reach = p + z * z / (2 * games), z * sqrt(p * (1 - p) / games + z * z / (4 * games * games))
    return [(middle - reach) / (1 + z * z / games), (middle + reach) / (1 + z * z / games)]
