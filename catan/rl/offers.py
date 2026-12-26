"""Opt-in: choose player trades by the best whole turn after the exchange. The usual negotiator uses fixed build priorities."""
from collections.abc import Callable, Sequence
from dataclasses import replace
from random import Random

import numpy as np

from catan.engine import PublicView, actions as A
from . import native
from .rollout import predict_values
from .search import SearchBot, determinize
from .trade_search import Negotiator
from .trade_search_value import deal, exchange, terms
from .turn_plans import MAX_ACTIONS

Ask = Callable[[PublicView, int], Sequence[int]]  # Rivals expected to accept an offer.


def settled(view: PublicView, offer: int | None = None, partner: int | None = None) -> PublicView:
    """The owner's view without a pending offer, after exchanging it with ``partner`` if one is given."""
    view = replace(view, pending_offer=None, accepted=())
    if offer is None:
        return view
    g, n, t, m = terms(offer)
    hand, counts = list(view.resources), list(view.resource_counts)
    hand[g] -= n
    hand[t] += m
    counts[view.player] += m - n
    counts[partner] += n - m
    return replace(view, resources=tuple(hand), resource_counts=tuple(counts))


class OfferSearch(Negotiator):
    limit = 60  # turns listed per exchange
    kept = 3  # turns compared by rollouts
    asked = 8  # offers put to the reply model
    offer_worlds, confirm_worlds = 8, 24
    margin = .003

    def __init__(self, bot: SearchBot, mode: str, settings: dict | None, ask: Ask):
        super().__init__(bot, mode, settings)
        if not native.ready(bot):
            raise ValueError("Offer search needs the compiled library")
        self.ask = ask

    def _turns(self, view: PublicView) -> tuple[list[tuple[int, ...]], float]:
        """The best turns by the network alone, and the value of the first."""
        plans, leaves = native.turns(view, self.limit, MAX_ACTIONS)
        values = predict_values(self.bot.weights, leaves, skip_zeros=True)
        order = np.argsort(-values, kind="stable")[:self.kept]
        return [plans[i] for i in order], float(values[order[0]])

    def worth(self, view: PublicView, offer: int, partners: Sequence[int], worlds: int) -> dict[int, tuple[float, float]]:
        """Our and each partner's gain in win chance, when we play the best turn we find with and without the exchange."""
        p = view.player
        partners = tuple(partners)
        given = replace(view, pending_offer=offer, accepted=partners)
        rng = Random(f"{self.bot.config.seed}:{view.turn}:{p}:{offer}:{worlds}")
        end = view.turn + 4 * self.bot.config.rounds
        branches = [(None, self._turns(settled(view))[0])]
        branches += [(q, self._turns(settled(view, offer, q))[0]) for q in partners]
        seats = p, *partners
        out = np.zeros((len(branches), worlds, self.kept, len(seats)))
        leaves, where = [], []
        for w in range(worlds):
            world = deal(given, rng)
            steals, dice = world.state.rng.getstate(), Random(rng.getrandbits(128)).getstate()
            for b, (q, lines) in enumerate(branches):
                sim = world
                if q is not None:
                    sim = world.clone()
                    exchange(sim, q, offer)
                _, winners, rows = native.rollouts(sim, [(line, True) for line in lines], steals, dice, p, end, seats=seats)
                leaves.append(rows)
                for a, winner in enumerate(winners):
                    if winner == -2:
                        where += [(b, w, a, k) for k in range(len(seats))]
                    else:
                        out[b, w, a] = [winner == seat for seat in seats]
        if where:
            out[tuple(zip(*where))] = predict_values(self.bot.weights, np.concatenate(leaves), skip_zeros=True)
        means = [out[b, :, :len(lines)].mean(0) for b, (_, lines) in enumerate(branches)]
        best = [m[m[:, 0].argmax()] for m in means]
        return {q: (float(best[b][0] - best[0][0]), float(best[b][b] - best[0][b])) for b, q in enumerate(partners, 1)}

    def _choose(self, view: PublicView, offer: int, partners: Sequence[int], worlds: int) -> tuple[float, int | None]:
        """The best partner's score, less a share of what the exchange gives them."""
        partners = [q for q in partners if view.visible_vp[q] < self.policy.limit or view.my_vp >= 9]
        best, choice, c = 0., None, self.policy
        if partners:
            for q, (gain, rival) in self.worth(view, offer, partners, worlds).items():
                danger = max(0, view.visible_vp[q] - view.my_vp)
                score = gain - (c.partner + c.danger * danger) * max(0., rival) - c.deficit * danger
                if score > max(best, self.margin):
                    best, choice = score, q
        return best, choice

    def respond(self, view: PublicView, moves: Sequence[int]) -> int:
        if view.turn_player != view.player:
            return super().respond(view, moves)
        partners = [q for q in view.accepted if A.CONFIRM + q in moves]
        _, choice = self._choose(view, view.pending_offer, partners, self.confirm_worlds)
        return A.CANCEL if choice is None else A.CONFIRM + choice

    def propose(self, view: PublicView, moves: Sequence[int], fallback: int) -> int:
        offers = [i for i in moves if i >= A.OFFER and i not in view.offers]
        if not offers or self._wins(view, fallback):
            return fallback
        p = view.player
        holder = max((q for q in range(view.num_players) if q != p), key=view.resource_counts.__getitem__)
        base = self._turns(settled(view))[1]
        gains, known = {}, {}
        for i in offers:
            g, n, t, m = terms(i)
            if 19 - view.bank[t] - view.resources[t] < m or view.resource_counts[holder] < m:
                continue
            after = settled(view, i, holder)
            if after.resources not in known:
                known[after.resources] = self._turns(after)[1] - base
            if known[after.resources] > 0:
                gains[i] = known[after.resources]
        best, choice = 0., fallback
        for i in sorted(gains, key=gains.get, reverse=True)[:self.asked]:
            partners = self.ask(view, i)
            if partners:
                score, _ = self._choose(view, i, partners, self.offer_worlds)
                if score > best:
                    best, choice = score, i
        return choice

    @staticmethod
    def _wins(view: PublicView, move: int) -> bool:
        if view.my_vp < 8 or move >= A.OFFER:
            return False
        trial = determinize(view, Random(0))
        trial.step(move)
        return trial.winner == view.player
