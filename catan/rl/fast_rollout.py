"""HeuristicBot's choices read straight from the mutable state, for search rollouts.

Every rollout move used to build a PublicView and list the legal actions. This module makes the same choice,
including ties, from the engine's own indices. It covers trades-off play after setup, where every rollout happens.
tests/turn_plans/test_fast_rollout.py checks it move by move against HeuristicBot.
"""
from functools import lru_cache
from random import Random

from catan.bots import HeuristicBot
from catan.bots.heuristic import CITY, DEV, PIPS, ROAD, SETTLEMENT, HeuristicWeights
from catan.engine import DESERT, GENERIC, Board, Game, Phase, actions as A
from catan.engine.board import EDGE_VERTICES, TILE_VERTICES, VERTEX_EDGES, VERTEX_NEIGHBORS, VERTEX_TILES
from catan.engine.game import _apply, _legal, _road_moves
from catan.engine.roads import BoardIndex
from catan.engine.state import State

PRE, DISCARD, ROBBER, MAIN, FREE, OVER = (
    Phase.PRE_ROLL, Phase.DISCARD, Phase.ROBBER, Phase.MAIN, Phase.FREE_ROAD, Phase.OVER)
_TRADE_ID = {(a.a, a.b): i for i, a in enumerate(A.ACTIONS[A.TRADE:A.ROBBER], A.TRADE)}


@lru_cache(maxsize=16)
def _sites(board: Board) -> tuple[tuple[tuple[int, int], ...], ...]:
    """(resource, pips) produced at each vertex, in HeuristicBot's summation order."""
    out = []
    for tiles in VERTEX_TILES:
        made: dict[int, int] = {}
        for t in tiles:
            r = board.resources[t]
            if r != DESERT:
                made[r] = made.get(r, 0) + PIPS[board.numbers[t]]
        out.append(tuple(made.items()))
    return tuple(out)


class _Seat:
    """The production and expansion facts one choice needs."""

    __slots__ = ("s", "index", "p", "w", "sites", "rates", "income", "graph")

    def __init__(self, s: State, index: BoardIndex, p: int, w: HeuristicWeights, sites) -> None:
        self.s, self.index, self.p, self.w, self.sites = s, index, p, w, sites
        self.rates, self.graph = s.trade_rates[p], index.graphs[p]
        self.income = income = [0] * 5
        buildings = s.buildings
        for v, owner in enumerate(s.owners):
            if owner == p:
                level = buildings[v]
                for r, pips in sites[v]:
                    income[r] += level * pips

    def site(self, v: int, upgrade: bool = False) -> float:
        w, income, made = self.w, self.income, self.sites[v]
        value, scarcity = w.resource_value, w.scarcity
        score = sum([pips * value[r] + scarcity / (1 + income[r]) for r, pips in made])
        if upgrade:
            return score
        score += w.diversity * len(made)
        port = self.s.board.vertex_harbor[v]
        if port == GENERIC:
            if max(self.rates) > 3:
                score += w.generic_port
        elif port >= 0 and self.rates[port] > 2:
            score += w.specific_port * (income[port] + dict(made).get(port, 0))
        return score

    def road(self, edge: int) -> float:
        s, graph, available = self.s, self.graph, self.index.available
        owners, roads = s.owners, s.roads
        best = 0.
        a, b = EDGE_VERTICES[edge]
        for start, end in ((a, b), (b, a)):
            if owners[start] != self.p and not (owners[start] == -1 and start in graph):
                continue
            if owners[end] != -1 or end in graph:
                continue
            score = self.site(end) if end in available else 0.
            for e, v in zip(VERTEX_EDGES[end], VERTEX_NEIGHBORS[end]):
                if e != edge and roads[e] == -1 and v in available and v not in graph:
                    score = max(score, self.w.road_discount * self.site(v))
            best = max(best, score + .5 * (len(graph.get(start, ())) == 1))
        return best

    def goals(self) -> list:
        s, index, p = self.s, self.index, self.p
        own, goals = len(index.settlements[p]), []
        if own and index.cities[p] < 4:
            goals.append(CITY)
        if own < 5 and not index.available.isdisjoint(self.graph):
            goals.append(SETTLEMENT)
        if s.dev_deck:
            goals.append(DEV)
        if s.roads.count(p) < 15:
            goals.append(ROAD)
        return goals

    def trade(self, hand: list[int], cost) -> int | None:
        need = [r for r, n in enumerate(cost) if n > hand[r]]
        bank, rates, income = self.s.bank, self.rates, self.income
        short = 0
        for r in need:
            n = cost[r] - hand[r]
            if n > bank[r]:
                return None
            short += n
        if not short:
            return None
        surplus = [(hand[r] - cost[r]) // rates[r] if hand[r] >= cost[r] else 0 for r in range(5)]
        if sum(surplus) < short:
            return None
        give = min([r for r in range(5) if surplus[r]], key=lambda r: (rates[r], -income[r]))
        return _TRADE_ID[give, min(need, key=income.__getitem__)]


def _robber(s: State, index: BoardIndex, p: int, w: HeuristicWeights) -> int:
    visible = [len(own) + 2 * index.cities[q] + 2 * (s.longest_road == q) + 2 * (s.largest_army == q)
               for q, own in enumerate(index.settlements)]
    owners, buildings, numbers = s.owners, s.buildings, s.board.numbers
    best, choice, last = None, -1, -1
    for i in _legal(s, index):
        tile, victim = divmod(i - A.ROBBER, 5)
        if tile != last:
            last, base, pips = tile, 0., PIPS[numbers[tile]]
            safe = not index.tile_players[tile] >> p & 1
            for v in TILE_VERTICES[tile]:
                owner = owners[v]
                if owner != -1 and owner != p:
                    base += pips * buildings[v] + w.leader * visible[owner]
        key = safe, base + (w.steal + w.leader * visible[victim - 1] if victim else 0.)
        if best is None or key > best:
            best, choice = key, i
    return choice


def choose(s: State, index: BoardIndex, bot: HeuristicBot, sites) -> int:
    """The move ``bot`` would make, for a trades-off state after setup."""
    p, phase, w = s.current_player, s.phase, bot.weights
    if phase == ROBBER:
        return _robber(s, index, p, w)
    if phase == DISCARD:
        hand = s.resources[p]
        held = [r for r in range(5) if hand[r]]
        if len(held) == 1:
            return A.DISCARD + held[0]
        seat = _Seat(s, index, p, w, sites)
        cost = min(seat.goals(), default=CITY, key=lambda c: sum(
            [n - h for n, h in zip(c, hand) if n > h]) + (c == ROAD))
        return A.DISCARD + max(held, key=lambda r: (hand[r] - cost[r], seat.income[r]))
    if phase == FREE:
        seat = _Seat(s, index, p, w, sites)
        return max(_road_moves(s, index, p), key=lambda i: seat.road(i - A.ROAD))

    cards, new = s.dev_cards[p], s.bought_this_turn
    playable = not s.dev_played
    if playable and cards[0] > new[0] and (s.largest_army != p or index.tile_players[s.robber] >> p & 1):
        return A.KNIGHT
    if phase == PRE:
        return A.ROLL

    if playable:
        if cards[2] > new[2]:  # Year of Plenty is rare. Leave its pairs to the original.
            return bot.choose(s.public_view(p), _legal(s, index))
        if cards[3] > new[3]:
            hand, bank = s.resources[p], s.bank
            outside = [19 - bank[r] - hand[r] for r in range(5)]
            most = max(outside)
            if most >= w.monopoly_minimum:
                return A.MONOPOLY + outside.index(most)
        if cards[1] > new[1] and _road_moves(s, index, p):
            return A.ROAD_BUILDING

    hand = s.resources[p]
    wood, brick, sheep, wheat, ore = hand
    rates = s.trade_rates[p]
    trades = any([n >= rate for n, rate in zip(hand, rates)])
    if not trades and not (wood and brick) and not (wheat and ore):
        return A.END_TURN  # Nothing is affordable.
    seat = _Seat(s, index, p, w, sites)
    own, cities = index.settlements[p], index.cities[p]
    if own and cities < 4:
        if ore >= 3 and wheat >= 2:
            return A.CITY + max(sorted(own), key=lambda v: seat.site(v, True))
        if trades and (move := seat.trade(hand, CITY)) is not None:
            return move
    if len(own) < 5 and (open_sites := index.available.intersection(seat.graph)):
        if wood and brick and sheep and wheat:
            return A.SETTLEMENT + max(sorted(open_sites), key=seat.site)
        if trades and (move := seat.trade(hand, SETTLEMENT)) is not None:
            return move
        settle = True
    else:
        settle = False
    if s.dev_deck:
        if sheep and wheat and ore:
            return A.BUY_DEV
        if trades and (move := seat.trade(hand, DEV)) is not None:
            return move
    if not settle and s.roads.count(p) < 15:  # Otherwise save wood and brick for the open site.
        if wood and brick:
            if moves := _road_moves(s, index, p):
                return max(moves, key=lambda i: seat.road(i - A.ROAD))
        if trades and (move := seat.trade(hand, ROAD)) is not None:
            return move
    return A.END_TURN


def advance(sim: Game, bot: HeuristicBot, p: int, end: int, dice: Random | None) -> None:
    """Play ``bot`` for every seat until p's main phase at or after turn ``end``, or the game's end."""
    s, index = sim.state, sim._board
    sites = _sites(s.board)
    sim._moves = None
    while s.phase != OVER:
        if s.phase == MAIN and s.turn >= end and s.turn_player == p:
            return
        action = choose(s, index, bot, sites)
        if action != A.ROLL:
            _apply(s, index, action)
        elif dice is None:
            sim.step(action)
        else:
            # Steals may consume a different number of random bits in each
            # branch. Keep the nth roll paired even after such divergence.
            s.rng, dice = dice, s.rng
            sim.step(action)
            s.rng, dice = dice, s.rng
