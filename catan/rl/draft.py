"""Vectorized opening forecasts over legal vertex pairs, independent of hidden state."""
from functools import lru_cache
from typing import NamedTuple, Sequence

import numpy as np

from catan.engine import Board, PublicView
from .search import _pips


def _economy(total: np.ndarray, right: np.ndarray, generic: np.ndarray,
             match: np.ndarray) -> np.ndarray:
    """Estimate purchasing power over 36 rolls, including the second hand."""
    supply = total + 1.35 * (right > 0)
    rates = np.where(match, 2, np.where(generic[..., None], 3, 4))
    # Two alternative early build plans. Discount surplus at actual trade
    # rates and credit flexible pairs that support either path.
    def plan(demand: list[int]) -> np.ndarray:
        wanted = np.minimum(supply, demand)
        trades = ((supply - wanted) / rates).sum(-1)
        return wanted.sum(-1) + 1.3 * trades

    army = plan([1, 1, 5, 9, 11])  # two cities, five cards and a road
    expand = plan([6, 6, 5, 7, 6])  # four roads, two sites, three cards, one city
    return (.65 * np.maximum(army, expand) + .35 * army
            + .4 * np.minimum(total[..., 3], total[..., 4]) + 1.3 * generic)


def opening(view: PublicView, moves: Sequence[int], prior: dict[int, float],
            *, economy: bool = False, connect: bool = False) -> int:
    scores = opening_scores(view, moves, prior, economy=economy, connect=connect)
    return moves[int(scores.argmax())]


class _Tables(NamedTuple):
    """What every forecast on a board starts from, by vertex pair (first pick, return pick) or by vertex. Read only."""
    total: np.ndarray
    right: np.ndarray
    generic: np.ndarray
    match: np.ndarray
    value: np.ndarray
    allowed: np.ndarray
    baseline: np.ndarray
    first_score: np.ndarray
    second: np.ndarray


@lru_cache(maxsize=16)
def _tables(board: Board) -> _Tables:
    income = np.array([_pips(board, i) for i in range(54)])
    ports = np.array(board.vertex_harbor)
    left, right = income[:, None], income[None]
    total = left + right
    generic = (ports[:, None] == 5) | (ports[None] == 5)
    specific = ports[:, None] == np.arange(5)
    match = specific[:, None] | specific[None]

    # Model complementary production, including the value of the first hand.
    weights = np.array([.9, .9, 1., 1.45, 1.55])
    value = (np.minimum(total, 5) + .55 * np.maximum(total - 5, 0)) @ weights
    value += (match * np.maximum(total - 2, 0)).sum(-1) * .8 + 2.3 * generic
    value += .65 * ((right > 0) @ weights)
    value += .6 * np.minimum(total.min(-1), 2)

    allowed = ~np.eye(54, dtype=bool)
    for i, neighbors in enumerate(board.vertex_neighbors):
        allowed[i, list(neighbors)] = False
    baseline = (np.minimum(total, 5) + .45 * np.maximum(total - 5, 0)
                + .5 * (right > 0)) @ [.78, .78, 1.05, 1.45, 1.55]
    baseline += .65 * (match * np.maximum(total - 2, 0)).sum(-1) + 1.8 * generic
    site = income @ [1., 1., .96, 1.24, 1.22] + .7 * (income > 0).sum(-1)
    site += 2.4 * (ports == 5)
    first_score = site + 2.2 * (income > 0).sum(-1) + .45 * (specific * income).sum(-1)
    second = site + ((right > 0) * (2.2 / (1 + left))).sum(-1)
    second += .45 * (specific[None] * total).sum(-1)
    tables = _Tables(total, right, generic, match, value, allowed, baseline, first_score, second)
    for table in tables:
        table.setflags(write=False)
    return tables


def opening_scores(view: PublicView, moves: Sequence[int], prior: dict[int, float],
                   *, economy: bool = False, connect: bool = False) -> np.ndarray:
    vertices = np.asarray(moves) - 77
    total, right, generic, match, value, allowed, baseline, first_score, second = _tables(view.board)
    if economy:
        value = .22 * value + .88 * _economy(total, right, generic, match)
    if connect:
        value = value.copy()
        from .routes import distances
        # A pair producing both road inputs can race for expansion. The first
        # road is fixed by our return pick, so use its actual endpoint then.
        value += 1.05 * np.minimum(5, total[..., :2].min(-1))
        value += .35 * np.minimum(4, total.min(-1))
        if view.setup_index < 4:
            distance = np.array([distances(view, v) for v in range(54)])
            value += .7 * np.clip(6 - distance, 0, 3)
        else:
            first = view.owners.index(view.player)
            edge = view.roads.index(view.player)
            tip = sum(view.board.edge_vertices[edge]) - first
            distance = np.array(distances(view, tip, blocked=first))
            value[first] += 1.25 * np.clip(5 - distance, 0, 3)
    policy = np.array([prior[i] for i in moves])
    if view.setup_index >= 4:
        first = view.owners.index(view.player)
        return value[first, vertices] + policy

    available = np.zeros(54, bool)
    available[vertices] = True
    seats = range(view.player + 1, 4)

    def forecast(paired: bool) -> np.ndarray:
        # One row per proposed first pick. Later seats place twice before our return.
        free = available & allowed[vertices]
        picks = {}
        for seat in seats:
            if paired:
                # Estimate the opponent's own pair search against greedy replies.
                future = free[:, None] & allowed[None]
                rivals = {}
                for q in range(seat + 1, 4):
                    rivals[q] = np.where(future, first_score, -np.inf).argmax(-1)
                    future &= allowed[rivals[q]]
                for q in reversed(rivals):
                    choice = np.where(future, second[rivals[q]], -np.inf).argmax(-1)
                    future &= allowed[choice]
                scores = np.where(future, baseline, -np.inf).max(-1)
            else:
                scores = first_score
            picks[seat] = np.where(free, scores, -np.inf).argmax(-1)
            free &= allowed[picks[seat]]
        cost = np.zeros(len(vertices))
        for seat in reversed(picks):
            a = picks[seat]
            b = np.where(free, (baseline if paired else second)[a], -np.inf).argmax(-1)
            cost += value[a, b] / 3
            free &= allowed[b]
        return np.where(free, value[vertices], -np.inf).max(-1) - .65 * cost

    score = .55 * forecast(True) + .45 * forecast(False)
    return score + policy
