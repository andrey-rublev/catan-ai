"""An opening-only estimate of who wins, learned from completed Hard games."""
from functools import lru_cache
from math import isfinite
from random import Random
from typing import Sequence

import numpy as np

from catan.engine import Board, PublicView
from . import forecast
from .draft import opening_scores
from .search import JudgedOpeningSearch, SearchBot, SearchConfig, _pips, determinize

FEATURE_COUNT = 40


def check_coefficients(values: object) -> tuple[float, ...]:
    """Validate the original-unit vector written by tools.next63.train."""
    if (not isinstance(values, (list, tuple)) or len(values) != FEATURE_COUNT
            or any(type(x) is not float or not isfinite(x) for x in values)):
        raise ValueError(f"Expected {FEATURE_COUNT} finite float draft coefficients")
    return tuple(values)


@lru_cache(maxsize=8)
def _production(board: Board) -> tuple[np.ndarray, np.ndarray]:
    income = np.array([_pips(board, v) for v in range(54)])
    supply = np.zeros(5)
    for resource, number in zip(board.resources, board.numbers):
        if resource >= 0:
            supply[resource] += 6 - abs(number - 7)
    return income, supply


def features(view: PublicView) -> np.ndarray:
    """One row per absolute seat. Only board geometry and publicly visible pieces/counts."""
    if view.turn != 1 or view.dice_roll or view.setup_index != 8:
        raise ValueError("Expected the completed four-seat draft before the first roll")
    board = view.board
    income, supply = _production(board)
    free = {v for v, owner in enumerate(view.owners)
            if owner < 0 and all(view.owners[u] < 0 for u in board.vertex_neighbors[v])}
    rows = []
    for p in range(4):
        a, b = (v for v, owner in enumerate(view.owners) if owner == p)
        total = income[a] + income[b]
        wood, brick, wool, grain, ore = total
        ports = {board.vertex_harbor[a], board.vertex_harbor[b]}
        numbers = {board.numbers[t] for v in (a, b) for t in board.vertex_tiles[v]
                   if board.numbers[t]}
        # An empty site one new road beyond either initial road. Do not
        # count a continuation through a settlement or across a rival road.
        sites = set()
        for edge, owner in enumerate(view.roads):
            if owner != p:
                continue
            for tip in board.edge_vertices[edge]:
                if view.owners[tip] < 0:
                    for e in board.vertex_edges[tip]:
                        dest = sum(board.edge_vertices[e]) - tip
                        if view.roads[e] < 0 and dest in free:
                            sites.add(dest)
        best = max((income[v].sum() for v in sites), default=0)
        complement = max((income[v][total == 0].sum() for v in sites), default=0)
        rows.append([
            *total, *(total > 0), *np.minimum(total, 4), *(total / supply),
            min(wood, brick), min(wood, brick, wool, grain), min(grain, ore),
            min(wool, grain, ore), min(grain * 3, ore * 2), max(total),
            max(income[a].sum(), income[b].sum()), len(numbers),
            sum(6 - abs(n - 7) for n in numbers), 5 in ports,
            sum(total[r] for r in ports if 0 <= r < 5),
            len(sites), best, complement, any(board.vertex_harbor[v] == 5 for v in sites),
            view.resource_counts[p], *(p == seat for seat in range(4)),
        ])
    return np.asarray(rows, dtype=float)


def probabilities(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    logits = x @ weights
    mass = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return mass / mass.sum(axis=-1, keepdims=True)


def fit(x: np.ndarray, winners: np.ndarray) -> np.ndarray:
    """Penalized conditional logit. Return coefficients in original units.

    Each game supplies one categorical observation. The Hessian contribution
    is the probability-weighted covariance of its four feature vectors.
    """
    if (x.ndim != 3 or x.shape[:2] != (len(winners), 4) or not len(winners)
            or not np.isfinite(x).all() or not np.isin(winners, range(4)).all()):
        raise ValueError("Expected finite boards with one winner each")
    x = x - x.mean(axis=1, keepdims=True)
    scale = np.sqrt((x * x).mean(axis=(0, 1)))
    scale[scale == 0] = 1
    x /= scale
    observed = x[np.arange(len(x)), winners].sum(axis=0)
    beta = np.zeros(x.shape[-1])
    penalty = 100.
    flat = x.reshape(-1, len(beta))
    for _ in range(20):
        prob = probabilities(x, beta)
        mean = (prob[:, None, :] @ x)[:, 0]
        grad = mean.sum(axis=0) - observed + penalty * beta
        hessian = flat.T @ (flat * prob.reshape(-1, 1)) - mean.T @ mean
        step = np.linalg.solve(hessian + penalty * np.eye(len(beta)), grad)
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            return beta / scale
    raise ArithmeticError("Draft model failed to converge")


class DraftOpener(SearchBot):
    """Use only as the settlement/road delegate of the installed planner."""

    def __init__(self, opener: SearchBot, coefficients: np.ndarray):
        if not isinstance(opener.config, JudgedOpeningSearch) or opener.forecast_values is None:
            raise ValueError("Expected Hard's judged opening")
        super().__init__(opener.weights, opener.config)
        self.forecast_values = opener.forecast_values
        self.coefficients = coefficients

    def finalists(self, view: PublicView, moves: Sequence[int], rng: Random,
                  prior: dict[int, float]) -> tuple[list[int], np.ndarray]:
        """Expose the top four scores of v11a-both's rival_blend before argmax."""
        cfg = self.config
        assert isinstance(cfg, JudgedOpeningSearch) and cfg.balanced_opening == "rival_blend"
        scores = opening_scores(view, moves, prior)
        shortlist = forecast._widen(view, moves, np.argsort(-scores, kind="stable")[:7])
        rng.seed(f"{rng.getrandbits(128)}:{view.board.numbers}:{view.board.resources}")
        initial = rng.getstate()
        early = view.setup_index < 3
        repeats = cfg.first_forecasts if early else cfg.later_forecasts

        def evaluate(indices: np.ndarray, realistic: bool = False) -> np.ndarray:
            return np.mean([forecast._evaluate(self, view, moves, rng, scores, indices,
                                               realistic=realistic) for _ in range(repeats)], axis=0)

        base = evaluate(shortlist)
        keep = np.argsort(-base, kind="stable")[:cfg.finalists]
        finalists, values = shortlist[keep], base[keep]
        if early:
            rng.setstate(initial)
            values = (values + evaluate(finalists, True)) / 2
        order = np.argsort(-values, kind="stable")
        return [moves[i] for i in finalists[order]], values[order]

    def _opening(self, view: PublicView, moves: Sequence[int], rng: Random,
                 prior: dict[int, float]) -> int:
        choices, scores = self.finalists(view, moves, rng, prior)
        planner = SearchBot(self.weights, SearchConfig(draft=True))
        drafts = forecast.Drafts.of(self, view)
        world = determinize(view, rng)
        for j, move in enumerate(choices):
            for rival in (planner, self.fast):
                game = world.clone()
                game.step(move)
                while not game.state.turn:
                    if rival is planner or game.current_player == view.player:
                        drafts.step(game, planner, "planner")
                    else:
                        drafts.step(game, rival, "heuristic")
                x = features(game.state.public_view(view.player))
                scores[j] += .5 * probabilities(x, self.coefficients)[view.player]
        # The common factor of 1/2 in the equal blend cannot change the rank.
        return choices[int(scores.argmax())]
