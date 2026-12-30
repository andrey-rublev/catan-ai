"""Authoritative simulation state and immutable per-seat snapshots."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from enum import IntEnum
from random import Random
from typing import NamedTuple

from .board import Board


class Phase(IntEnum):
    SETUP_SETTLEMENT = 0
    SETUP_ROAD = 1
    PRE_ROLL = 2
    DISCARD = 3
    ROBBER = 4
    MAIN = 5
    FREE_ROAD = 6
    OVER = 7


class DevCard(IntEnum):
    KNIGHT = 0
    ROAD_BUILDING = 1
    YEAR_OF_PLENTY = 2
    MONOPOLY = 3
    VICTORY_POINT = 4


DECK = (0,) * 14 + (1, 2, 3) * 2 + (4,) * 5
Vector = tuple[int, ...]


class Exchange(NamedTuple):
    turn: int
    proposer: int
    partner: int
    offer: int


@dataclass(frozen=True, slots=True)
class PublicView:
    player: int
    num_players: int
    board: Board
    phase: Phase
    current_player: int
    turn_player: int
    turn: int
    max_turns: int
    dice_roll: int
    robber: int
    setup_index: int
    setup_vertex: int
    free_roads: int
    pending_discards: Vector
    winner: int | None
    owners: Vector
    buildings: Vector
    roads: Vector
    bank: Vector
    trade_rates: tuple[Vector, ...]
    resources: Vector
    resource_counts: Vector
    dev_cards: Vector
    bought_this_turn: Vector
    dev_counts: Vector
    deck_size: int
    dev_played: bool
    knights: Vector
    largest_army: int | None
    road_lengths: Vector
    longest_road: int | None
    visible_vp: Vector
    my_vp: int
    player_trades: bool = False
    offers: Vector = ()
    pending_offer: int | None = None
    accepted: Vector = ()
    last_trade: Exchange | None = None


class State:
    def __init__(self, board: Board, num_players: int, rng: Random, max_turns: int,
                 *, player_trades: bool = False):
        self.board = board
        self.num_players = n = num_players
        self.rng = rng
        self.max_turns = max_turns
        self.player_trades = player_trades
        self.offers: Vector = ()
        self.pending_offer: int | None = None
        self.accepted: Vector = ()
        self.last_trade: Exchange | None = None
        self.dev_deck = list(DECK)
        rng.shuffle(self.dev_deck)
        self.resources = [[0] * 5 for _ in range(n)]
        self.bank = [19] * 5
        self.trade_rates = [[4] * 5 for _ in range(n)]
        self.dev_cards = [[0] * 5 for _ in range(n)]
        self.bought_this_turn = [0] * 5
        self.dev_played = False
        self.knights = [0] * n
        self.owners = [-1] * len(board.vertex_xy)
        self.buildings = [0] * len(board.vertex_xy)
        self.roads = [-1] * len(board.edge_vertices)
        self.road_lengths = [0] * n
        self.longest_road: int | None = None
        self.largest_army: int | None = None
        self.robber = board.first_robber()
        # What lies under the clouds of maps.py. Never part of a public view.
        self.hidden = board.hide(rng) if board.fog else {}
        self.pending_discards = [0] * n
        self.phase = Phase.SETUP_SETTLEMENT
        self.turn = self.turn_player = self.current_player = 0
        self.setup_index = self.free_roads = self.dice_roll = 0
        self.setup_vertex = -1
        self.winner: int | None = None

    def clone(self, *, share_rng: bool = False) -> State:
        """Independent copy. Share the generator only when no copy will draw from it."""
        other = State.__new__(State)
        other.__dict__.update(self.__dict__)
        if not share_rng:
            other.rng = copy(self.rng)
        for name in ("dev_deck", "bank", "bought_this_turn", "knights", "owners",
                     "buildings", "roads", "road_lengths", "pending_discards"):
            setattr(other, name, getattr(self, name).copy())
        for name in ("resources", "trade_rates", "dev_cards"):
            setattr(other, name, [row.copy() for row in getattr(self, name)])
        return other

    def visible_vp(self, player: int) -> int:
        points = sum(self.buildings[v] for v, p in enumerate(self.owners) if p == player)
        return points + 2 * (self.longest_road == player) + 2 * (self.largest_army == player)

    def victory_points(self, player: int) -> int:
        return self.visible_vp(player) + self.dev_cards[player][DevCard.VICTORY_POINT]

    def public_view(self, player: int) -> PublicView:
        if not 0 <= player < self.num_players:
            raise ValueError("Invalid player")
        visible = tuple(map(self.visible_vp, range(self.num_players)))
        return PublicView(
            player, self.num_players, self.board, self.phase, self.current_player,
            self.turn_player, self.turn, self.max_turns, self.dice_roll, self.robber,
            self.setup_index, self.setup_vertex, self.free_roads, tuple(self.pending_discards),
            self.winner, tuple(self.owners), tuple(self.buildings), tuple(self.roads),
            tuple(self.bank), tuple(map(tuple, self.trade_rates)), tuple(self.resources[player]),
            tuple(map(sum, self.resources)), tuple(self.dev_cards[player]),
            tuple(self.bought_this_turn) if player == self.turn_player else (0,) * 5,
            tuple(map(sum, self.dev_cards)), len(self.dev_deck), self.dev_played,
            tuple(self.knights), self.largest_army, tuple(self.road_lengths), self.longest_road,
            visible, visible[player] + self.dev_cards[player][DevCard.VICTORY_POINT],
            self.player_trades, self.offers, self.pending_offer, self.accepted, self.last_trade,
        )
