"""Vectorized opening forecasts over legal vertex pairs, independent of hidden state."""
from typing import Sequence

import numpy as np

from catan.engine import PublicView
from .search import _income


def opening(view: PublicView, moves: Sequence[int], prior: dict[int, float]) -> int:
    vertices = np.asarray(moves) - 77
    income = np.array([_income(view, i) for i in range(54)])
    ports = np.array(view.board.vertex_harbor)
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
    policy = np.array([prior[i] for i in moves])
    if view.setup_index >= 4:
        first = view.owners.index(view.player)
        return moves[int((value[first, vertices] + policy).argmax())]

    available = np.zeros(54, bool)
    available[vertices] = True
    allowed = ~np.eye(54, dtype=bool)
    for i, neighbors in enumerate(view.board.vertex_neighbors):
        allowed[i, list(neighbors)] = False
    baseline = (np.minimum(total, 5) + .45 * np.maximum(total - 5, 0)
                + .5 * (right > 0)) @ [.78, .78, 1.05, 1.45, 1.55]
    baseline += .65 * (match * np.maximum(total - 2, 0)).sum(-1) + 1.8 * generic
    site = income @ [1., 1., .96, 1.24, 1.22] + .7 * (income > 0).sum(-1)
    site += 2.4 * (ports == 5)
    first_score = site + 2.2 * (income > 0).sum(-1) + .45 * (specific * income).sum(-1)
    second = site + ((right > 0) * (2.2 / (1 + left))).sum(-1)
    second += .45 * (specific[None] * total).sum(-1)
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
    return moves[int((score + policy).argmax())]
