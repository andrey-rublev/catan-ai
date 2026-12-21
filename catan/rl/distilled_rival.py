"""Small linear rankers for the intervening settlement picks only."""
from random import Random
from typing import Sequence

import numpy as np

from catan.engine import PublicView
from catan.engine.actions import SETTLEMENT
from .draft import opening_scores
from .forecast import _widen
from .search import SearchBot, _income


def shortlist_features(view: PublicView, moves: Sequence[int], prior: dict[int, float]
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scores = opening_scores(view, moves, prior)
    ids = _widen(view, moves, np.argsort(-scores, kind="stable")[:7])
    vertices = [moves[i] - SETTLEMENT for i in ids]
    income = np.array([_income(view, v) for v in vertices])
    total = income
    ports = np.array([view.board.vertex_harbor[v] for v in vertices])
    generic = ports == 5
    specific = ports[:, None] == np.arange(5)
    returning = view.setup_index >= 4
    if returning:
        first = view.owners.index(view.player)
        total = income + _income(view, first)
        generic |= view.board.vertex_harbor[first] == 5
        specific |= view.board.vertex_harbor[first] == np.arange(5)
    draft = scores[ids]
    policy = np.array([prior[moves[i]] for i in ids])
    # Bottom three are production additions, whose draft rank can vary widely.
    features = np.column_stack((
        draft, np.maximum(draft, draft.max() - 2), policy, np.log(policy + .001),
        income, income > 0, np.maximum(total - 5, 0), generic,
        (specific * total).sum(1), np.minimum(total[:, 3], total[:, 4]),
        np.minimum(total[:, 0], total[:, 1]), total.min(1),
    ))
    if returning:
        features = np.column_stack((features, total > 0, (income[:, 0] * income[:, 1] > 0),
                                    income[:, 3] * income[:, 4] > 0))
    else:
        # The last first pick has an immediate return, so pair quality matters more.
        features = np.column_stack((features, draft * view.player, income * view.player))
    return scores, ids, features - features.mean(axis=0)


class DistilledBot(SearchBot):
    def _opening(self, view: PublicView, moves: Sequence[int], rng: Random,
                 prior: dict[int, float]) -> int:
        from .distilled_weights import COEFFICIENTS

        _, ids, x = shortlist_features(view, moves, prior)
        values = x @ COEFFICIENTS[int(view.setup_index >= 4)]
        return moves[int(ids[values.argmax()])]
