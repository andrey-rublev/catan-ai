"""Choose player trades by the best whole turn after the exchange. The usual negotiator uses fixed build priorities."""
from collections.abc import Callable, Sequence
from dataclasses import replace
import json
from math import comb, log
from pathlib import Path
from random import Random

import numpy as np

from catan.engine import PublicView, actions as A
from . import native
from .rollout import predict_values
from .search import SearchBot, determinize
from .trade_search import Negotiator
from .trade_search_value import deal, exchange, terms
from .trading import TradeBot
from .turn_plans import MAX_ACTIONS

Chances = dict[int, dict[int, float]]  # For each offer, how likely each rival is to accept it.
Ask = Callable[[PublicView, Sequence[int]], Chances]
REPLIES = Path(__file__).with_name("offer_replies.json")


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


def holding(view: PublicView, rival: int, resource: int, count: int) -> float:
    """The chance that a rival has ``count`` cards of a resource, if the cards we cannot see were dealt at random."""
    wanted = 19 - view.bank[resource] - view.resources[resource]
    unseen = sum(19 - b - h for b, h in zip(view.bank, view.resources))
    hand = view.resource_counts[rival]
    return 1 - sum(comb(wanted, k) * comb(unseen - wanted, hand - k) for k in range(count)) / comb(unseen, hand)


class ReplyModel:
    """How likely Hard rivals are to accept an offer, from public information only.

    Hard accepts when rollouts say the exchange helps it enough. The same comparison is made here from each rival's side, on hands
    dealt at random, and a logistic model fitted to real replies (tools/offers.py) turns the result into a chance.
    """
    worlds = 8

    def __init__(self, bot: SearchBot, policy, weights: Sequence[float] | None = None):
        self.bot, self.policy = bot, policy
        self.weights = np.array(json.loads(REPLIES.read_text())["weights"] if weights is None else weights)

    def features(self, view: PublicView, offers: Sequence[int]) -> dict[tuple[int, int], np.ndarray]:
        """One row for each offer and rival that might accept it."""
        p, c = view.player, self.policy
        if view.visible_vp[p] >= c.limit:  # Hard then refuses everything.
            return {}
        held = {}
        for i in offers:
            _, _, t, m = terms(i)
            for q in range(view.num_players):
                if q != p and view.resource_counts[q] >= m and (chance := holding(view, q, t, m)) > 0:
                    held[i, q] = chance
        rng = Random(f"replies:{self.bot.config.seed}:{view.turn}:{p}:{len(view.offers)}")
        plain, leaves, where = settled(view), [], []
        out: dict[tuple, np.ndarray] = {}
        for w in range(self.worlds):
            world = determinize(plain, rng)
            dice = Random(rng.getrandbits(128)).getstate()
            hands = world.state.resources
            fits = [(i, q) for i, q in held if hands[q][terms(i)[2]] >= terms(i)[3]]
            for i, q in [(None, q) for q in {q for _, q in fits}] + fits:
                sim = world
                if i is not None:
                    sim = world.clone()
                    exchange(sim, q, i)
                _, (winner,), rows = native.rollouts(sim, [((), False)], sim.state.rng.getstate(), dice, q, view.turn + 1, seats=(q, p))
                if winner == -2:
                    leaves.append(rows)
                    where.append((w, i, q))
                else:
                    out[w, i, q] = np.array([winner == q, winner == p], float)
        if where:
            values = predict_values(self.bot.weights, np.concatenate(leaves), skip_zeros=True).reshape(-1, 2)
            out.update(zip(where, values))
        rows = {}
        for (i, q), chance in held.items():
            risk = c.risk + c.danger * max(0, view.visible_vp[p] - view.visible_vp[q])
            gains = [out[w, i, q] - out[w, None, q] for w in range(self.worlds) if (w, i, q) in out]
            gain, ours = np.mean(gains, 0) if gains else (0., 0.)
            use = gain - c.margin - risk * max(0., ours)
            _, n, _, m = terms(i)
            chance = min(max(chance, .01), .99)
            rows[i, q] = np.array([1, log(chance / (1 - chance)), not gains, np.clip(use / .02, -4, 4), np.clip(use / .1, -2, 2),
                                   np.mean([g[0] > c.margin + risk * max(0., g[1]) for g in gains]) if gains else 0.,
                                   n - m, len(view.offers), view.visible_vp[p] - view.visible_vp[q]], float)
        return rows

    def __call__(self, view: PublicView, offers: Sequence[int]) -> Chances:
        out: Chances = {i: {} for i in offers}
        for (i, q), row in self.features(view, offers).items():
            out[i][q] = float(1 / (1 + np.exp(-row @ self.weights)))
        return out


def search_offers(trader: TradeBot, ask: Ask | None = None) -> None:
    """Let ``trader`` find its own offers by search. It goes on answering other players' offers with its own settings."""
    policy = trader.negotiator.policy
    trader.negotiator = OfferSearch(trader.planner, "selective", None, ask or ReplyModel(trader.planner, policy))
    trader.negotiator.policy = policy


class OfferSearch(Negotiator):
    limit = 60  # turns listed per exchange
    kept = 3  # turns compared by rollouts
    asked = 16  # offers put to the reply model
    tried = 6  # offers then compared by rollouts
    unlikely = .05  # rivals below this chance are ignored
    offer_worlds, confirm_worlds = 8, 24
    margin = .003

    def __init__(self, bot: SearchBot, mode: str, settings: dict | None, ask: Ask | None = None):
        super().__init__(bot, mode, settings)
        if not native.ready(bot):
            raise ValueError("Offer search needs the compiled library")
        self.ask = ask or ReplyModel(bot, self.policy)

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

    def _scores(self, view: PublicView, offer: int, partners: Sequence[int], worlds: int) -> dict[int, float]:
        """What the exchange is worth with each partner, less a share of what it gives them. Only those worth making."""
        partners = [q for q in partners if view.visible_vp[q] < self.policy.limit or view.my_vp >= 9]
        out, c = {}, self.policy
        for q, (gain, rival) in (self.worth(view, offer, partners, worlds) if partners else {}).items():
            danger = max(0, view.visible_vp[q] - view.my_vp)
            score = gain - (c.partner + c.danger * danger) * max(0., rival) - c.deficit * danger
            if score > self.margin:
                out[q] = score
        return out

    def respond(self, view: PublicView, moves: Sequence[int]) -> int:
        if view.turn_player != view.player:
            return super().respond(view, moves)
        partners = [q for q in view.accepted if A.CONFIRM + q in moves]
        scores = self._scores(view, view.pending_offer, partners, self.confirm_worlds)
        return A.CONFIRM + max(scores, key=scores.get) if scores else A.CANCEL

    def gains(self, view: PublicView, moves: Sequence[int]) -> dict[int, float]:
        """What each new offer would add to our best turn, by the network alone. Best first, only those that help."""
        offers = [i for i in moves if i >= A.OFFER and i not in view.offers]
        if not offers:
            return {}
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
        return {i: gains[i] for i in sorted(gains, key=gains.get, reverse=True)}

    def propose(self, view: PublicView, moves: Sequence[int], fallback: int) -> int:
        if self._wins(view, fallback):
            return fallback
        gains = self.gains(view, moves)
        chances = self.ask(view, list(gains)[:self.asked]) if gains else {}
        likely = {i: {q: x for q, x in rivals.items() if x >= self.unlikely} for i, rivals in chances.items()}
        some = {i: 1 - np.prod([1 - x for x in rivals.values()]) for i, rivals in likely.items() if rivals}
        best, choice = 0., fallback
        for i in sorted(some, key=lambda i: some[i] * gains[i], reverse=True)[:self.tried]:
            # Everyone answers, then we pick the best partner. A deal must leave enough cards for all who might accept.
            _, _, t, m = terms(i)
            room = (19 - view.bank[t] - view.resources[t]) // m
            partners = sorted(likely[i], key=likely[i].get, reverse=True)[:room]
            scores = self._scores(view, i, partners, self.offer_worlds)
            total, left = 0., 1.
            for q in sorted(scores, key=scores.get, reverse=True):
                total += left * likely[i][q] * scores[q]
                left *= 1 - likely[i][q]
            if total > best:
                best, choice = total, i
        return choice

    @staticmethod
    def _wins(view: PublicView, move: int) -> bool:
        if view.my_vp < 8 or move >= A.OFFER:
            return False
        trial = determinize(view, Random(0))
        trial.step(move)
        return trial.winner == view.player
