"""Reply probabilities from the proposer's view. No opponent identity at inference."""
from collections.abc import Sequence
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
from random import Random

import numpy as np

from catan.bots.heuristic import _Position, _leader, _value
from catan.engine import PublicView, actions as A
from .offers import Chances, FastOfferSearch, FastReplies, OfferSearch, settled
from .search import SearchBot
from .trade_search import NegotiationSettings
from .trade_search_value import paired, terms
from .trading import TradeBot

MIXED = Path(__file__).with_name("offer_mixed.json")
_value_of = lru_cache(32768)(_value)


class MixedFeatures(FastReplies):
    """Combine rollout evidence with how often a random feasible hand improves a build."""
    worlds = 3

    def forget(self) -> None:
        super().forget()
        self.extra = {}

    def features(self, view: PublicView, offers: Sequence[int]) -> dict[tuple[int, int], np.ndarray]:
        rows = super().features(view, offers)
        p = view.player
        if not rows:
            return rows
        leader = _leader(view, p)
        pool = [r for r in range(5) for _ in range(19 - view.resources[r] - view.bank[r])]
        goals = {}
        for (i, q), row in rows.items():
            if (i, q) in self.extra:
                rows[i, q] = np.array([*row, *self.extra[i, q]])
                continue
            g, n, t, m = terms(i)
            if q not in goals:
                goals[q] = tuple(_Position(replace(view, player=q), self.bot.fast.weights).goals())
            # Condition on owning the payment by rejection, with exact holding
            # odds already in row[1]. Smooth small sample sizes towards 1/2.
            rng = Random(f"build:{self.bot.config.seed}:{view.turn}:{p}:{q}:{i}")
            hits = seen = 0
            for _ in range(16):
                cards = rng.sample(pool, view.resource_counts[q])
                if cards.count(t) < m:
                    continue
                hand = [cards.count(r) for r in range(5)]
                before = _value_of(tuple(hand), goals[q])
                hand[g] += n
                hand[t] -= m
                hits += _value_of(tuple(hand), goals[q]) > before
                seen += 1
            self.extra[i, q] = (leader, n < m, leader or n < m, m == 2, (hits + .5) / (seen + 1),
                                view.resource_counts[q], view.visible_vp[p], g >= 3, t >= 3)
            rows[i, q] = np.array([*row, *self.extra[i, q]])
        return rows


class Beliefs:
    """Two logistic experts, mixed with each rival's own public reply likelihood."""
    def __init__(self, weights: np.ndarray):
        self.weights = weights
        self.hard: dict[int, float] = {}

    def predict(self, seat: int, row: np.ndarray) -> tuple[float, np.ndarray]:
        chances = 1 / (1 + np.exp(-self.weights @ row))
        prior = self.hard.get(seat, 1 / 7)
        return float(prior * chances[0] + (1 - prior) * chances[-1]), chances

    def update(self, seat: int, chances: np.ndarray, accepted: bool) -> None:
        if len(chances) == 1:
            return
        likelihood = chances if accepted else 1 - chances
        prior = self.hard.get(seat, 1 / 7)
        hard = prior * likelihood[0]
        self.hard[seat] = float(hard / (hard + (1 - prior) * likelihood[1]))


class MixedReplies(MixedFeatures):
    def __init__(self, bot: SearchBot, policy: NegotiationSettings):
        super().__init__(bot, policy, ())
        self.forget()
        self.beliefs = Beliefs(np.array(json.loads(MIXED.read_bytes())["weights"]))
        self.estimates: dict[tuple[int, int], np.ndarray] = {}

    def __call__(self, view: PublicView, offers: Sequence[int]) -> Chances:
        out = {i: {} for i in offers}
        self.estimates.clear()
        for (i, q), row in self.features(view, offers).items():
            out[i][q], self.estimates[i, q] = self.beliefs.predict(q, row)
        return out


class _Adaptive:
    """Offer search that learns from each rival's public replies. Goes before the search it extends."""
    unlikely = .025
    position: PublicView | None = None

    def _setup(self, policy: NegotiationSettings) -> None:
        self.policy = policy
        self.previous: PublicView | None = None
        self.pending: tuple[int, ...] = ()

    def observe(self, view: PublicView) -> None:
        """The owner's next decision shows either the accepting seats or a unanimous refusal."""
        last = self.previous
        if last is None or view.board != last.board or view.player != last.player or view.turn < last.turn:
            self.replies.beliefs.hard.clear()
            self.pending = ()
            self.position = None
        elif self.pending and last.turn == view.turn and self.pending == view.offers:
            for (i, q), chances in self.replies.estimates.items():
                if i == self.pending[-1]:
                    self.replies.beliefs.update(q, chances, q in view.accepted)
            self.pending = ()
        self.previous = view

    def propose(self, view: PublicView, moves: Sequence[int], fallback: int) -> int:
        if view.visible_vp[view.player] >= self.policy.limit:
            return fallback
        # One-for-two requests crowd out feasible deals at the ranking cut.
        # Only include them once a rival probably uses rollout replies.
        if max(self.replies.beliefs.hard.values(), default=0.) < .5:
            moves = [i for i in moves if i < A.OFFER or terms(i)[1] >= terms(i)[3]]
        choice = super().propose(view, moves, fallback)
        self.pending = (*view.offers, choice) if choice != fallback else ()
        return choice


class MixedOfferSearch(_Adaptive, FastOfferSearch):
    limit, ranked, asked, tried = 24, 40, 8, 3

    def __init__(self, bot: SearchBot, policy: NegotiationSettings):
        self.replies = MixedReplies(bot, policy)
        super().__init__(bot, "selective", None, self.replies)
        self._setup(policy)


class WideOfferSearch(MixedOfferSearch):
    """More turns, exchanges and offers, within Hard's time now that the value network is compiled (docs/wide_offers.md)."""
    limit, ranked, asked, tried, offer_worlds = 60, 160, 16, 5, 6


class SlowMixedSearch(_Adaptive, OfferSearch):
    """Expert's slower and wider offer search with the same reply model. Opt-in (tools/expert_mixed.py)."""

    def __init__(self, bot: SearchBot, policy: NegotiationSettings):
        self.replies = MixedReplies(bot, policy)
        super().__init__(bot, "selective", None, self.replies)
        self._setup(policy)

    def propose(self, view: PublicView, moves: Sequence[int], fallback: int) -> int:
        plain = replace(settled(view), offers=())
        if plain != self.position:  # The reply features are kept until the position changes.
            self.position = plain
            self.replies.forget()
        return super().propose(view, moves, fallback)


def slow_offers(trader: TradeBot) -> None:
    """Let ``trader`` search slowly, as the app's Expert does, and adapt to each rival."""
    trader.negotiator = SlowMixedSearch(trader.planner, trader.negotiator.policy)
    trader.planner.leaves = trader.planner.ranker = None  # Hard's shortcuts


class FairReplySearch(MixedOfferSearch):
    """Hard's offer search, but other players' offers are taken whenever they help us. Opt-in (tools/fair_replies.py).

    Our own gain already counts what an exchange does for its owner, so there is no second charge for that.
    """
    reply_worlds, reply_margin = 24, .003

    def respond(self, view: PublicView, moves: Sequence[int]) -> int:
        owner = view.turn_player
        if owner == view.player:
            return super().respond(view, moves)
        if A.ACCEPT not in moves or view.visible_vp[owner] >= self.policy.limit:
            return A.DECLINE
        gain, _ = paired(self.bot, view, self.reply_worlds)[owner]
        return A.ACCEPT if gain > self.reply_margin else A.DECLINE


def fair_replies(trader: TradeBot) -> None:
    """Let ``trader``, which searches as Hard does, answer offers by ``FairReplySearch``."""
    trader.negotiator = FairReplySearch(trader.planner, trader.negotiator.policy)
    trader.planner.leaves, trader.planner.ranker = trader.negotiator.values, trader.negotiator.rank
