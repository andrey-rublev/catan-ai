"""Hard's offer search with a small copy of the value network in front, so that it can look at as much as Expert does (docs/student.md)."""
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from catan.engine import PublicView
from . import native
from .offer_mixed import MixedReplies, _Adaptive
from .offers import FastOfferSearch
from .rollout import Leaves, _sites
from .trading import TradeBot
from .turn_plans import MAX_ACTIONS


class Student:
    """Win chances for leaves that differ in few inputs, as those of one search do."""

    def __init__(self, path: Path):
        with np.load(path) as data:
            w = {k: data[k].astype(np.float32) for k in data.files}
        inputs = len(w["w0"][0]) - 20
        self.rows = np.ascontiguousarray(w["w0"][:, :inputs].T)
        self.income = np.ascontiguousarray(w["w0"][:, inputs:].T)
        self.layers = [(np.ascontiguousarray(w[f"w{i}"].T), w[f"b{i}"]) for i in (1, 2)]
        self.bias = w["b0"]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.concatenate([self._some(x[i:i + 128]) for i in range(0, len(x), 128)])

    def _some(self, x: np.ndarray) -> np.ndarray:
        used, varied = np.flatnonzero(x[0]), np.flatnonzero((x != x[0]).any(0))
        h = (x.take(varied, 1) - x[0].take(varied)) @ self.rows.take(varied, 0)
        sites = _sites(x)
        levels = sites[:, :, :4] + 2 * sites[:, :, 4:8]
        # Every row is the same island, so one table of what each corner earns serves all.
        h += np.tensordot(levels, sites[0, :, 16:], (1, 0)).reshape(len(x), -1) @ self.income
        h += x[0].take(used) @ self.rows.take(used, 0) + self.bias
        (second, b), (last, c) = self.layers
        z = np.maximum(np.maximum(h, 0, out=h) @ second + b, 0)
        return 1 / (1 + np.exp(-(z @ last + c)[:, 0]))


class StudentOfferSearch(_Adaptive, FastOfferSearch):
    """The student looks at many turns, exchanges and rollouts. The full network compares the few best offers and confirms deals."""
    limit, asked, tried, kept = 60, 16, 6, 3
    offer_worlds = 8
    checked, check_worlds = 2, 6

    def __init__(self, trader: TradeBot, student: Student):
        bot, policy = trader.planner, trader.negotiator.policy
        self.replies = MixedReplies(bot, policy)
        super().__init__(bot, "selective", None, self.replies)
        self._setup(policy)
        self.full, self.values = Leaves(bot.weights), student

    def _best(self, hands: Sequence[PublicView], count: int) -> dict[tuple, float]:
        listed = [native.turns(view, self.limit, MAX_ACTIONS) for view in hands]
        values = self.values(np.concatenate([x for _, x in listed]))
        out, at = {}, 0
        for view, (plans, _) in zip(hands, listed):
            some = values[at:at + len(plans)]
            at += len(plans)
            order = np.argsort(-some, kind="stable")[:self.kept]
            self.found[view.resources] = [plans[i] for i in order]
            out[view.resources] = float(some[order[0]])
        return out

    def _with_full(self, call, *args):
        student, self.values = self.values, self.full
        try:
            return call(*args)
        finally:
            self.values = student

    def choose(self, view: PublicView, options: list[tuple[int, float, float]]) -> int:
        best = sorted(options, key=lambda x: x[1], reverse=True)[:self.checked]
        again = [self._with_full(self._option, view, i, self.check_worlds) for i, *_ in best]
        self.agreed = max(again, key=lambda x: x[1])
        return self.agreed[0]

    def propose(self, view: PublicView, moves: Sequence[int], fallback: int) -> int:
        self.agreed = None
        choice = super().propose(view, moves, fallback)
        if self.agreed and self.agreed[1] <= 0:  # The full network sees no gain in any of them.
            self.pending = ()
            return fallback
        return choice

    def respond(self, view: PublicView, moves: Sequence[int]) -> int:
        return self._with_full(super().respond, view, moves)


def student_offers(trader: TradeBot, path: Path) -> None:
    """Let ``trader``, which searches as Hard does, look for offers with the student at ``path``."""
    student = Student(path)
    trader.negotiator = StudentOfferSearch(trader, student)
    trader.planner.leaves, trader.planner.ranker = trader.negotiator.full, student
