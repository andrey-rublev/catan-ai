"""Single-decision transitions for island self-play."""
from __future__ import annotations

from operator import index
from random import Random

import numpy as np
from numpy.typing import NDArray

from . import actions as A
from .board import Board, DESERT, GENERIC
from .maps import ISLANDS
from .roads import BoardIndex, holder
from .state import DevCard, Exchange, Phase, State

SETUP, INITIAL_ROAD, PRE, DISCARD, ROBBER, MAIN, FREE, OVER = Phase
_ROLLS = tuple(i + j for i in range(1, 7) for j in range(1, 7))
_TRADES = tuple(tuple((A.TRADE + 4 * i + k, j)
                      for k, j in enumerate(j for j in range(5) if j != i))
                for i in range(5))
_TRADE_IDS = tuple(tuple(i for i, _ in pairs) for pairs in _TRADES)
_ROLL_ONLY = [A.ROLL]
_OFFERS = tuple(tuple(range(A.OFFER + 8 * a, A.OFFER + 8 * (a + 1))) for a in range(10))
_COSTS = {
    A.ROAD: ((0, 1), (1, 1)),
    A.SETTLEMENT: ((0, 1), (1, 1), (2, 1), (3, 1)),
    A.CITY: ((3, 2), (4, 3)),
    A.BUY_DEV: ((2, 1), (3, 1), (4, 1)),
}


def _pay(s: State, p: int, purchase: int) -> None:
    for r, count in _COSTS[purchase]:
        s.resources[p][r] -= count
        s.bank[r] += count


def _produce(s: State, board: BoardIndex, roll: int) -> None:
    sites = board.production[roll]
    terrain = s.board.resources
    if not sites:
        return
    # When supplies cover even all-city production, pay claims directly.
    if min(s.bank) >= 2 * len(sites):
        for t, v, p in sites:
            if t != s.robber:
                r, n = terrain[t], s.buildings[v]
                s.resources[p][r] += n
                s.bank[r] -= n
        return

    claims: dict[int, dict[int, int]] = {}
    for t, v, p in sites:
        if t != s.robber:
            demand = claims.setdefault(terrain[t], {})
            demand[p] = demand.get(p, 0) + s.buildings[v]
    for r, players in claims.items():
        if len(players) > 1 and sum(players.values()) > s.bank[r]:
            continue
        for p, count in players.items():
            n = min(count, s.bank[r])
            s.resources[p][r] += n
            s.bank[r] -= n


def _next_discard(s: State) -> None:
    for p, count in enumerate(s.pending_discards):
        if count:
            s.phase, s.current_player = DISCARD, p
            return
    s.phase, s.current_player = ROBBER, s.turn_player


def _roll(s: State, board: BoardIndex) -> None:
    s.dice_roll = s.rng.choice(_ROLLS)
    if s.dice_roll == 7:
        for p, hand in enumerate(s.resources):
            count = sum(hand)
            s.pending_discards[p] = count // 2 if count > 7 else 0
        _next_discard(s)
    else:
        _produce(s, board, s.dice_roll)
        s.phase = MAIN


# For each tile and 4-bit victim set, precompute legal (tile, victim) IDs.
_ROBBER_MOVES = tuple(
    tuple(tuple(A.robber_id(t, q) for q in range(4) if mask & (1 << q))
          or (A.robber_id(t),) for mask in range(16))
    for t in range(64)
)


def _robber_actions(s: State, board: BoardIndex, p: int) -> list[int]:
    eligible = 0
    for q, hand in enumerate(s.resources):
        if q != p and any(hand):
            eligible |= 1 << q
    moves = []
    for t, players in enumerate(board.tile_players):
        if t != s.robber and t not in s.board.fog:
            moves.extend(_ROBBER_MOVES[t][players & eligible])
    return moves


def _reveal(s: State, p: int, sites: tuple[int, ...], card: bool) -> None:
    """Turn over the hidden tiles at these corners. Whoever finds land by road takes one card of it."""
    found = {t: s.hidden[t] for v in sites for t in s.board.vertex_tiles[v] if t in s.board.fog}
    if not found:
        return
    s.board = s.board.reveal(found)
    s.hidden = {t: land for t, land in s.hidden.items() if t not in found}
    for r, _ in found.values():
        if card and r != DESERT and s.bank[r]:
            s.resources[p][r] += 1
            s.bank[r] -= 1


def _settle(s: State, board: BoardIndex, p: int, v: int) -> None:
    if s.board.fog:
        _reveal(s, p, (v,), card=False)
    s.owners[v], s.buildings[v] = p, 1
    board.settle(s, p, v)
    port = s.board.vertex_harbor[v]
    if port == GENERIC:
        s.trade_rates[p] = [min(3, rate) for rate in s.trade_rates[p]]
    elif port != -1:
        s.trade_rates[p][port] = 2

    if s.phase == SETUP:
        if s.setup_index >= s.num_players:
            for t in s.board.vertex_tiles[v]:
                r = s.board.resources[t]
                if r != DESERT:
                    s.resources[p][r] += 1
                    s.bank[r] -= 1
        s.phase, s.setup_vertex = INITIAL_ROAD, v
    else:
        # Degree at most three, so only one opponent can have a through road.
        incident = [s.roads[e] for e in s.board.vertex_edges[v]]
        for q in incident:
            if q != -1 and q != p and incident.count(q) >= 2:
                board.update_roads(s, q)
                break


def _advance_setup(s: State) -> None:
    s.setup_index += 1
    s.setup_vertex = -1
    n, i = s.num_players, s.setup_index
    if i == 2 * n:
        s.phase, s.turn = PRE, 1
    else:
        s.phase = SETUP
        s.turn_player = s.current_player = i if i < n else 2 * n - i - 1


def _road_moves(s: State, board: BoardIndex, p: int) -> list[int]:
    if s.roads.count(p) == 15:
        return []
    return [A.ROADS[e] for e in sorted(board.frontiers[p])]


def _replies(s: State, p: int, offer: int) -> list[int]:
    _, give, want = A.decode(offer)
    r, n = A.bundle(want)
    if p != s.turn_player:
        return [A.DECLINE, A.ACCEPT] if s.resources[p][r] >= n else [A.DECLINE]
    g, count = A.bundle(give)
    moves = [A.CANCEL]
    if s.resources[p][g] >= count:
        moves.extend(A.CONFIRM + q for q in s.accepted if s.resources[q][r] >= n)
    return moves


def _negotiate(s: State, p: int, i: int) -> None:
    """Suspend ordinary MAIN moves until everyone replies and the owner decides."""
    owner = s.turn_player
    if s.pending_offer is None:
        s.offers += (i,)
        s.pending_offer = i
        s.current_player = (owner + 1) % s.num_players
        return
    if p != owner:
        if i == A.ACCEPT:
            s.accepted += (p,)
        s.current_player = (p + 1) % s.num_players
        if s.current_player != owner or s.accepted:
            return
    elif i != A.CANCEL:
        q = i - A.CONFIRM
        _, give, want = A.decode(s.pending_offer)
        for source, target, code in ((p, q, give), (q, p, want)):
            r, count = A.bundle(code)
            s.resources[source][r] -= count
            s.resources[target][r] += count
        s.last_trade = Exchange(s.turn, p, q, s.pending_offer)
    s.pending_offer = None
    s.accepted = ()


def _legal(s: State, board: BoardIndex) -> list[int]:
    p, phase = s.current_player, s.phase
    hand = s.resources[p]
    if phase == PRE:
        if s.dev_played or not any(s.dev_cards[p]):
            return _ROLL_ONLY
        moves = [A.ROLL]
    elif phase == MAIN:
        if s.pending_offer is not None:
            return _replies(s, p, s.pending_offer)
        moves = [A.END_TURN]
        wood, brick, sheep, wheat, ore = hand
        if wood and brick:
            moves.extend(_road_moves(s, board, p))
            if sheep and wheat and len(board.settlements[p]) < 5:
                sites = board.available.intersection(board.graphs[p])
                moves.extend(A.SETTLEMENTS[v] for v in sorted(sites))
        if ore >= 3 and wheat >= 2 and board.cities[p] < 4:
            moves.extend(A.CITIES[v] for v in sorted(board.settlements[p]))
        if sheep and wheat and ore and s.dev_deck:
            moves.append(A.BUY_DEV)
        rates = s.trade_rates[p]
        for r in range(5):
            if hand[r] >= rates[r]:
                if 0 in s.bank:
                    moves.extend(i for i, receive in _TRADES[r] if s.bank[receive])
                else:
                    moves.extend(_TRADE_IDS[r])
    elif phase == ROBBER:
        return _robber_actions(s, board, p)
    elif phase == DISCARD:
        return [A.DISCARD + r for r, n in enumerate(hand) if n]
    elif phase == FREE:
        return _road_moves(s, board, p)
    elif phase == SETUP:
        free = s.board.sites(board.available) if s.board.name else board.available
        return [A.SETTLEMENTS[v] for v in sorted(free)]
    elif phase == INITIAL_ROAD:
        return [A.ROADS[e] for e in s.board.vertex_edges[s.setup_vertex] if s.roads[e] == -1]
    else:
        return []

    if not s.dev_played:
        cards, new = s.dev_cards[p], s.bought_this_turn
        if cards[0] > new[0]:
            moves.append(A.KNIGHT)
        if cards[1] > new[1] and _road_moves(s, board, p):
            moves.append(A.ROAD_BUILDING)
        if cards[2] > new[2]:
            if sum(s.bank) == 1:
                moves.append(A.SINGLE_PLENTY + s.bank.index(1))
            else:
                for i in range(A.PLENTY, A.TRADE):
                    _, a, b = A.ACTIONS[i]
                    if s.bank[a] and s.bank[b] > (a == b):
                        moves.append(i)
        if cards[3] > new[3]:
            moves.extend(range(A.MONOPOLY, A.PLENTY))
    if phase == MAIN and s.player_trades and len(s.offers) < A.MAX_OFFERS:
        for r, count in enumerate(hand):
            if count:
                moves.extend(_OFFERS[r])
                if count >= 2:
                    moves.extend(_OFFERS[r + 5])
    return moves


def _play_card(s: State, p: int, i: int, a: int, b: int) -> None:
    s.dev_played = True
    if i == A.KNIGHT:
        s.dev_cards[p][DevCard.KNIGHT] -= 1
        s.knights[p] += 1
        s.largest_army = holder(s.knights, s.largest_army, 3)
        s.phase = ROBBER
    elif i == A.ROAD_BUILDING:
        s.dev_cards[p][DevCard.ROAD_BUILDING] -= 1
        s.free_roads = min(2, 15 - s.roads.count(p))
        s.phase = FREE
    elif A.MONOPOLY <= i < A.PLENTY:
        s.dev_cards[p][DevCard.MONOPOLY] -= 1
        for q, hand in enumerate(s.resources):
            if q != p:
                s.resources[p][a] += hand[a]
                hand[a] = 0
    else:
        s.dev_cards[p][DevCard.YEAR_OF_PLENTY] -= 1
        for r in (a, b):
            if r != -1:
                s.bank[r] -= 1
                s.resources[p][r] += 1


def _apply(s: State, board: BoardIndex, i: int) -> None:
    p = s.current_player
    if A.OFFER <= i < A.TRADE_ACTION_SPACE_SIZE:
        _negotiate(s, p, i)
        return
    if i == A.ROLL:
        _roll(s, board)
        return
    if i == A.END_TURN:
        if s.turn >= s.max_turns:
            s.phase = OVER
            return
        s.turn += 1
        s.offers = ()
        s.current_player = s.turn_player = (p + 1) % s.num_players
        s.dice_roll = 0
        s.dev_played = False
        s.bought_this_turn = [0] * 5
        s.phase = PRE
        # Only a road award can have raised the next seat's score off-turn.
        if s.longest_road == s.turn_player and board.won(s, s.turn_player):
            s.phase, s.winner = OVER, s.turn_player
        return
    if i < A.OFFER:
        _, a, b = A.ACTIONS[i]
    else:
        i, a, b = A.MORE[i]
    if s.phase == DISCARD:
        s.resources[p][a] -= 1
        s.bank[a] += 1
        s.pending_discards[p] -= 1
        if not s.pending_discards[p]:
            _next_discard(s)
        return
    if s.phase == ROBBER:
        s.robber = a
        if b != -1:
            victim = s.resources[b]
            k = s.rng.randrange(sum(victim))
            for r, count in enumerate(victim):
                k -= count
                if k < 0:
                    victim[r] -= 1
                    s.resources[p][r] += 1
                    break
        s.phase = MAIN if s.dice_roll else PRE
        return
    if A.TRADE <= i < A.ROBBER:
        rate = s.trade_rates[p][a]
        s.resources[p][a] -= rate
        s.bank[a] += rate
        s.resources[p][b] += 1
        s.bank[b] -= 1
        return
    if A.ROAD <= i < A.SETTLEMENT:
        if s.phase == MAIN:
            _pay(s, p, A.ROAD)
        s.roads[a] = p
        board.connect(s, p, a)
        board.update_roads(s, p, a)
        if s.board.fog:
            _reveal(s, p, s.board.edge_vertices[a], card=True)
        if s.phase == INITIAL_ROAD:
            _advance_setup(s)
            return
        if s.phase == FREE:
            s.free_roads -= 1
            if not s.free_roads or not _road_moves(s, board, p):
                s.free_roads = 0
                s.phase = MAIN if s.dice_roll else PRE
    elif A.SETTLEMENT <= i < A.CITY:
        if s.phase == MAIN:
            _pay(s, p, A.SETTLEMENT)
        _settle(s, board, p, a)
    elif A.CITY <= i < A.DISCARD:
        _pay(s, p, A.CITY)
        s.buildings[a] = 2
        board.upgrade(p, a)
    elif i == A.BUY_DEV:
        _pay(s, p, A.BUY_DEV)
        card = s.dev_deck.pop()
        s.dev_cards[p][card] += 1
        s.bought_this_turn[card] += 1
    else:
        _play_card(s, p, i, a, b)
    if board.won(s, p):
        s.winner, s.phase = p, OVER


class Game:
    """Owns a State. Mutate only via step. Re-wrap an edited state to refresh legal moves."""
    def __init__(self, state: State, *, like: Game | None = None):
        """``like`` is any game with the same pieces on the board. Copying its index beats rebuilding it."""
        self.state = state
        self._board = like._board.clone() if like else BoardIndex(state)
        self._moves: list[int] | None = None

    @classmethod
    def new(cls, num_players: int = 4, seed: int | None = None, *,
            beginner: bool = False, separate_red: bool = True, max_turns: int = 500,
            player_trades: bool = False, island: str | None = None) -> Game:
        if not 2 <= index(num_players) <= 4 or index(max_turns) < 1:
            raise ValueError("Expected 2 to 4 players and a positive turn limit")
        rng = Random(seed)
        board = ISLANDS[island].make(rng, separate_red) if island else Board._generate(rng, beginner, separate_red)
        return cls(State(board, num_players, rng, max_turns, player_trades=player_trades))

    @property
    def current_player(self) -> int:
        return self.state.current_player

    @property
    def winner(self) -> int | None:
        return self.state.winner

    @property
    def is_over(self) -> bool:
        return self.state.phase == OVER

    def clone(self, *, share_rng: bool = False) -> Game:
        other = Game.__new__(Game)
        other.state = self.state.clone(share_rng=share_rng)
        other._board = self._board.clone()
        other._moves = None
        return other

    def legal_actions(self) -> list[int]:
        if self._moves is None:
            self._moves = _legal(self.state, self._board)
        return self._moves.copy()

    def legal_mask(self) -> NDArray[np.bool_]:
        size = (A.MAP_ACTION_SPACE_SIZE if self.state.board.name else
                A.TRADE_ACTION_SPACE_SIZE if self.state.player_trades else A.ACTION_SPACE_SIZE)
        mask = np.zeros(size, dtype=np.bool_)
        mask[self.legal_actions()] = True
        return mask

    def random_playout(self, policy: Random) -> int:
        """Play through to termination in place. Return the number of decisions."""
        s, board = self.state, self._board
        self._moves = None
        steps = 0
        while s.phase != OVER:
            moves = _legal(s, board)
            action = moves[0] if len(moves) == 1 else policy.choice(moves)
            _apply(s, board, action)
            steps += 1
        return steps

    def step(self, action_int: int) -> None:
        i = index(action_int)
        if i not in (self._moves if self._moves is not None else _legal(self.state, self._board)):
            raise ValueError(f"Illegal action {i} in phase {self.state.phase.name}")
        self._moves = None
        _apply(self.state, self._board, i)
