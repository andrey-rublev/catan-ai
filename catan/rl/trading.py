"""Trade-enabled inference shared by Windows workers and the room adapter."""
from dataclasses import replace
from typing import NamedTuple, Sequence

import numpy as np

from catan.bots import HeuristicBot
from catan.bots.heuristic import _Position
from catan.engine import Game, PublicView, actions as A
from .encode import INPUT_SIZE, TO_ENGINE, TRADE_TO_ENGINE, encode
from .rollout import Weights, predict
from .search import SearchBot, SearchConfig


def room_moves(game: Game) -> list[int]:
    moves = game.legal_actions()
    if game.state.pending_offer is None and game.state.turn <= 3 * game.state.num_players:
        return [i for i in moves if i < A.ACTION_SPACE_SIZE]
    return moves


def _legacy_weights(weights: Weights) -> Weights:
    # Search simulates ordinary play. Share the trunk and omit negotiation inputs.
    return {**weights, "first.weight": weights["first.weight"][:, :INPUT_SIZE],
            "policy.weight": weights["policy.weight"][:A.ACTION_SPACE_SIZE],
            "policy.bias": weights["policy.bias"][:A.ACTION_SPACE_SIZE]}


def prior(view: PublicView, moves: Sequence[int], advisor: HeuristicBot) -> np.ndarray:
    """Public log-priors. The policy learns corrections including whether to pass."""
    bias = np.full(A.TRADE_ACTION_SPACE_SIZE, -np.inf, np.float32)
    if view.pending_offer is not None:
        bias[list(moves)] = 0
        bias[advisor.choose(view, moves)] = 2
    else:
        bias[A.END_TURN] = 0
        pos = _Position(view, advisor.weights)
        goals = pos.goals()
        hand = view.resources
        for move in moves:
            if move < A.OFFER or move in view.offers:
                continue
            _, give, take = A.decode(move)
            g, n = A.bundle(give)
            t, m = A.bundle(take)
            if 19 - view.bank[t] - hand[t] < m:
                continue
            # Prefer exchanges that immediately fund a build, including a
            # second choice of payment if the first offer was declined.
            finishes = any(hand[t] < cost[t] <= hand[t] + m and hand[g] - n >= cost[g]
                           and all(r == t or hand[r] >= cost[r] for r in range(5))
                           for cost in goals)
            bias[move] = (1. if finishes else -5.) - 2 * abs(n - m) - .4 * len(view.offers)
    return bias[TRADE_TO_ENGINE[view.player]]


class Experience(NamedTuple):
    obs: np.ndarray
    bias: np.ndarray
    action: int
    logp: float
    value: float


class TradeBot:
    """Use the checkpoint's planner for builds, then negotiate before passing."""

    def __init__(self, weights: Weights, search: SearchConfig | None, *,
                 trade_search: str | None = None, trade_settings: dict | None = None,
                 values: Weights | None = None):
        self.weights = weights
        self.learned = len(weights["policy.bias"]) == A.TRADE_ACTION_SPACE_SIZE
        self.planner = SearchBot(_legacy_weights(weights), search) if search else None
        if values is not None:
            if self.learned or self.planner is None:
                raise ValueError("A value network requires a legacy policy with a planner")
            self.planner.use_values(values)
        self.advisor = HeuristicBot()
        self.negotiator = None
        if trade_search is not None:
            from .trade_search import Negotiator
            if self.learned or self.planner is None:
                raise ValueError("Trade search requires a legacy policy with a planner")
            searched = trade_search in ("offers", "offers2", "offers3")
            self.negotiator = Negotiator(self.planner, "selective" if searched else trade_search, trade_settings)
            if searched:
                from . import native
                if native.ready(self.planner):
                    if trade_search != "offers":
                        from .offer_mixed import MixedOfferSearch, WideOfferSearch
                        kind = WideOfferSearch if trade_search == "offers3" else MixedOfferSearch
                        self.negotiator = kind(self.planner, self.negotiator.policy)
                        self.planner.leaves, self.planner.ranker = self.negotiator.values, self.negotiator.rank
                    else:
                        from .offers import search_offers
                        search_offers(self, fast=True)
                if trade_settings:
                    # Only our own side. The model of how rivals answer keeps theirs.
                    self.negotiator.policy = replace(self.negotiator.policy, limit=trade_settings["limit"])

    def act(self, game: Game, legal_actions: Sequence[int]) -> int:
        return self.choose(game, legal_actions)[0]

    def choose(self, game: Game, moves: Sequence[int],
               rng: np.random.Generator | None = None) -> tuple[int, Experience | None]:
        if observe := getattr(self.negotiator, "observe", None):
            observe(game.state.public_view(game.current_player))
        if len(moves) == 1:
            return int(moves[0]), None
        p = game.current_player
        if not self.planner and self.learned:
            return self._raw(game, moves, rng), None
        if game.state.pending_offer is None:
            legacy = [i for i in moves if i < A.ACTION_SPACE_SIZE]
            if (self.planner and len(legacy) != len(moves) and getattr(self.negotiator, "first", False)
                    and game.state.public_view(p).my_vp < 8):
                # This negotiator only asks for the planner's move when it could win.
                offer = self.negotiator.propose(game.state.public_view(p), moves, A.END_TURN)
                return (offer if offer >= A.OFFER else self.planner.act(game, legacy)), None
            action = (self.planner.act(game, legacy) if self.planner
                      else self._raw(game, legacy, rng))
            if self.negotiator and len(legacy) != len(moves):
                return self.negotiator.propose(game.state.public_view(p), moves, action), None
            if action != A.END_TURN or len(legacy) == len(moves):
                return action, None
            if not self.learned:
                proposal = self.advisor.act(game, moves)
                return (proposal if proposal >= A.OFFER else action), None
        elif not self.learned:
            if self.negotiator:
                return self.negotiator.respond(game.state.public_view(p), moves), None
            return self.advisor.act(game, moves), None

        view = game.state.public_view(p)
        bias = prior(view, moves, self.advisor)
        if np.isfinite(bias).sum() == 1:
            return int(TRADE_TO_ENGINE[p, bias.argmax()]), None
        x = encode(view, trades=True).flat()
        logits, value = predict(self.weights, x[None], np.isfinite(bias)[None])
        # END_TURN already won the build search. It is the zero reference
        # here, independent of the scale of the old build logits.
        logits[0, A.END_TURN] = 0
        scores = logits[0] + bias
        if rng is None:
            return int(TRADE_TO_ENGINE[p, scores.argmax()]), None
        index = int((scores + rng.gumbel(size=len(scores))).argmax())
        scores -= scores.max()
        logp = float(scores[index] - np.log(np.exp(scores).sum()))
        return int(TRADE_TO_ENGINE[p, index]), Experience(x, bias, index, logp, float(value[0]))

    def _raw(self, game: Game, moves: Sequence[int], rng: np.random.Generator | None) -> int:
        p = game.current_player
        order = (TRADE_TO_ENGINE if self.learned else TO_ENGINE)[p]
        mask = np.zeros(len(order), bool)
        mask[list(moves)] = True
        x = encode(game.state.public_view(p), trades=self.learned).flat()
        logits, _ = predict(self.weights, x[None], mask[order][None])
        if rng is not None:
            logits += rng.gumbel(size=logits.shape)
        return int(order[logits.argmax()])
