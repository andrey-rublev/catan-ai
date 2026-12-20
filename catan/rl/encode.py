"""Public observations in clockwise order starting at the acting seat."""
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from catan.engine import ACTION_SPACE_SIZE, ActionType, Board, Game, Phase, PublicView
from catan.engine import actions as A, decode, encode as action_id


class Observation(NamedTuple):
    tiles: np.ndarray
    vertices: np.ndarray
    edges: np.ndarray
    globals: np.ndarray

    def flat(self) -> np.ndarray:
        return np.concatenate(self, axis=None)


TILES = (19, 9)
VERTICES = (54, 21)
EDGES = (72, 4)
GLOBALS = 20 + 4 * 14 + len(Phase) + 7
INPUT_SIZE = sum(n * d for n, d in (TILES, VERTICES, EDGES)) + GLOBALS
# Enabled, budget, pending bundles, accepters, last bundles, participants and turn.
TRADE_INPUT_SIZE = INPUT_SIZE + 2 + 20 + 4 + 20 + 8 + 1


def trade_features(view: PublicView) -> np.ndarray:
    x = np.zeros(TRADE_INPUT_SIZE - INPUT_SIZE, np.float32)
    if not view.player_trades:
        return x
    x[:2] = 1, (A.MAX_OFFERS - len(view.offers)) / A.MAX_OFFERS
    if view.pending_offer is not None:
        _, give, take = decode(view.pending_offer)
        x[2 + give] = x[12 + take] = 1
        for seat in view.accepted:
            x[22 + (seat - view.player) % 4] = 1
    if view.last_trade is not None:
        turn, proposer, partner, offer = view.last_trade
        _, give, take = decode(offer)
        x[26 + give] = x[36 + take] = 1
        x[46 + (proposer - view.player) % 4] = 1
        x[50 + (partner - view.player) % 4] = 1
        x[54] = turn / view.max_turns
    return x


@lru_cache(maxsize=64)
def _terrain(board: Board) -> tuple[np.ndarray, np.ndarray]:
    tiles = np.zeros(TILES, np.float32)
    vertices = np.zeros(VERTICES, np.float32)
    for i, (resource, number) in enumerate(zip(board.resources, board.numbers)):
        tiles[i, resource if resource >= 0 else 5] = 1
        if number:
            pips = 6 - abs(number - 7)
            tiles[i, 6:8] = number / 12, pips / 5
            for vertex in board.tile_vertices[i]:
                vertices[vertex, 16 + resource] += pips / 5
    for i, harbor in enumerate(board.vertex_harbor):
        if harbor >= 0:
            vertices[i, 8 + harbor] = 1
    return tiles, vertices


def encode(view: PublicView, *, trades: bool = False) -> Observation:
    if view.num_players != 4:
        raise ValueError("Neural policies require four seats")
    me = view.player
    base_tiles, base_vertices = _terrain(view.board)
    tiles, vertices = base_tiles.copy(), base_vertices.copy()
    tiles[view.robber, 8] = 1
    if view.setup_vertex >= 0:
        vertices[view.setup_vertex, 14] = 1
    for i, p in enumerate(view.owners):
        if p >= 0:
            vertices[i, (p - me) % 4 + 4 * (view.buildings[i] - 1)] = 1
    for vertex in view.board.tile_vertices[view.robber]:
        vertices[vertex, 15] = 1
    edges = np.zeros(EDGES, np.float32)
    for i, p in enumerate(view.roads):
        if p >= 0:
            edges[i, (p - me) % 4] = 1

    features = [x / 10 for x in (*view.resources, *view.dev_cards, *view.bought_this_turn)]
    features.extend(x / 19 for x in view.bank)
    for seat in range(4):
        p = (me + seat) % 4
        features.extend((
            view.resource_counts[p] / 20, view.dev_counts[p] / 10, view.visible_vp[p] / 10,
            view.road_lengths[p] / 15, view.knights[p] / 14, view.longest_road == p,
            view.largest_army == p, view.turn_player == p, view.pending_discards[p] / 10,
            *(x / 4 for x in view.trade_rates[p]),
        ))
    features.extend(view.phase == phase for phase in Phase)
    features.extend((view.my_vp / 10, view.turn / view.max_turns, view.dice_roll / 12,
                     view.setup_index / 8, view.free_roads / 2, view.deck_size / 25,
                     view.dev_played))
    if trades:
        features.extend(trade_features(view))
    return Observation(tiles, vertices, edges, np.asarray(features, dtype=np.float32))


def _absolute(index: int, seat: int) -> int:
    action = decode(index)
    if action.kind == ActionType.MOVE_ROBBER and action.b >= 0:
        return action_id(action._replace(b=(action.b + seat) % 4))
    return index


# Maps policy indices (relative victims) to the engine's absolute action IDs.
TO_ENGINE = np.array([[_absolute(i, p) for i in range(ACTION_SPACE_SIZE)] for p in range(4)])
TRADE_TO_ENGINE = np.tile(np.arange(A.TRADE_ACTION_SPACE_SIZE), (4, 1))
TRADE_TO_ENGINE[:, :ACTION_SPACE_SIZE] = TO_ENGINE
for _seat in range(4):
    TRADE_TO_ENGINE[_seat, A.CONFIRM:] = A.CONFIRM + (np.arange(4) + _seat) % 4


def decision(game: Game, *, trades: bool = False) -> tuple[np.ndarray, np.ndarray]:
    seat = game.current_player
    mask = game.legal_mask()
    if trades and len(mask) == ACTION_SPACE_SIZE:
        mask = np.pad(mask, (0, A.TRADE_ACTION_SPACE_SIZE - ACTION_SPACE_SIZE))
    order = TRADE_TO_ENGINE if trades else TO_ENGINE
    return encode(game.state.public_view(seat), trades=trades).flat(), mask[order[seat]]
