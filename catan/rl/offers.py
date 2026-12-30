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
from .rollout import Leaves, predict_values
from .search import SearchBot, determinize
from .trade_search import Negotiator
from .trade_search_value import terms
from .trading import TradeBot
from .turn_plans import MAX_ACTIONS

Chances = dict[int, dict[int, float]]  # For each offer, how likely each rival is to accept it.
Ask = Callable[[PublicView, Sequence[int]], Chances]
REPLIES = Path(__file__).with_name("offer_replies.json")
RANKER = Path(__file__).with_name("offer_rank.npz")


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
        self.values = lambda leaves: predict_values(bot.weights, leaves, skip_zeros=True)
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
        # What q and we win without the exchange, for each rival, then with each one that is possible.
        ways = [(None, q) for q in dict.fromkeys(q for _, q in held)] + list(held)
        cases = [native.Case(None if i is None else q, (0, 0, 0, 0) if i is None else terms(i), [((), False)], q, (q, p)) for i, q in ways]
        out: dict[tuple, np.ndarray] = {}
        if cases:
            winners, leaves = native.traded(settled(view), cases, (), self.worlds, rng, view.turn + 1)
            open_ = np.argwhere(winners == -2).tolist()
            for w, k in np.argwhere(winners >= -1).tolist():
                out[w, *ways[k]] = np.array([winners[w, k] == ways[k][1], winners[w, k] == p], float)
            if open_:
                values = self.values(leaves).reshape(-1, 2)
                out.update(((w, *ways[k]), v) for (w, k), v in zip(open_, values))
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


def search_offers(trader: TradeBot, ask: Ask | None = None, *, fast: bool = False) -> None:
    """Let ``trader`` find its own offers by search. It goes on answering other players' offers with its own settings."""
    policy = trader.negotiator.policy
    # Hard may leave players out of trades from another number of points on. Its model of the rivals keeps their own limit.
    rivals = getattr(getattr(trader.negotiator, "ask", None), "policy", policy)
    search, replies = (FastOfferSearch, FastReplies) if fast else (OfferSearch, ReplyModel)
    trader.negotiator = search(trader.planner, "selective", None, ask or replies(trader.planner, rivals))
    trader.negotiator.policy = policy
    # A trader that searched the fast way before must also plan its turns as usual again.
    trader.planner.leaves, trader.planner.ranker = (trader.negotiator.values, trader.negotiator.rank) if fast else (None, None)


class OfferSearch(Negotiator):
    first = True  # Offers are found before the build is planned.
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
        self.values = lambda leaves: predict_values(bot.weights, leaves, skip_zeros=True)
        self.ask = ask or ReplyModel(bot, self.policy)

    def _turns(self, view: PublicView) -> tuple[list[tuple[int, ...]], float]:
        """The best turns by the network alone, and the value of the first."""
        plans, leaves = native.turns(view, self.limit, MAX_ACTIONS)
        values = self.values(leaves)
        order = np.argsort(-values, kind="stable")[:self.kept]
        return [plans[i] for i in order], float(values[order[0]])

    def worth(self, view: PublicView, offer: int, partners: Sequence[int], worlds: int) -> dict[int, tuple[float, float]]:
        """Our and each partner's gain in win chance, when we play the best turn we find with and without the exchange."""
        p = view.player
        partners = tuple(partners)
        plain, (_, _, t, m) = settled(view), terms(offer)
        rng = Random(f"{self.bot.config.seed}:{view.turn}:{p}:{offer}:{worlds}")
        end = view.turn + 4 * self.bot.config.rounds
        branches = [(None, self._turns(plain)[0])]
        branches += [(q, self._turns(settled(view, offer, q))[0]) for q in partners]
        seats = p, *partners
        cases = [native.Case(q, terms(offer), [(line, True) for line in lines], p, seats) for q, lines in branches]
        winners, leaves = native.traded(plain, cases, [(q, t, m) for q in partners], worlds, rng, end)
        out = (winners[:, :, None] == np.array(seats)).astype(float)  # by world, arm and seat
        if len(leaves):
            out[winners == -2] = self.values(leaves).reshape(-1, len(seats))
        average, ends = out.mean(0), np.cumsum([len(lines) for _, lines in branches])
        means = [average[stop - len(lines):stop] for stop, (_, lines) in zip(ends, branches)]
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
        if view.turn < 2 or self._wins(view, fallback):  # The first hands follow from the settlements.
            return fallback
        gains = self.gains(view, moves)
        chances = self.ask(view, list(gains)[:self.asked]) if gains else {}
        likely = {i: {q: x for q, x in rivals.items() if x >= self.unlikely} for i, rivals in chances.items()}
        some = {i: 1 - np.prod([1 - x for x in rivals.values()]) for i, rivals in likely.items() if rivals}
        self.likely = likely
        options = [self._option(view, i, self.offer_worlds)
                   for i in sorted(some, key=lambda i: some[i] * gains[i], reverse=True)[:self.tried]]
        options = [x for x in options if x[1] > 0]
        return self.choose(view, options) if options else fallback

    def _option(self, view: PublicView, offer: int, worlds: int) -> tuple[int, float, float]:
        """The offer, what we expect from it, and the chance of no deal."""
        # Everyone answers, then we pick the best partner. A deal must leave enough cards for all who might accept.
        likely, (_, _, t, m) = self.likely[offer], terms(offer)
        room = (19 - view.bank[t] - view.resources[t]) // m
        scores = self._scores(view, offer, sorted(likely, key=likely.get, reverse=True)[:room], worlds)
        total, left = 0., 1.
        for q in sorted(scores, key=scores.get, reverse=True):
            total += left * likely[q] * scores[q]
            left *= 1 - likely[q]
        return offer, total, left

    def choose(self, view: PublicView, options: list[tuple[int, float, float]]) -> int:
        """Pick an offer from (offer, expected gain, chance of no deal), as if it were the last one this turn."""
        return max(options, key=lambda x: x[1])[0]

    @staticmethod
    def _wins(view: PublicView, move: int) -> bool:
        if view.my_vp < 8 or move >= A.OFFER:
            return False
        trial = determinize(view, Random(0))
        trial.step(move)
        return trial.winner == view.player


class FastReplies(ReplyModel):
    """``ReplyModel`` that keeps what it worked out until the position changes."""
    worlds = 4

    def __init__(self, bot: SearchBot, policy, weights: Sequence[float] | None = None):
        super().__init__(bot, policy, weights)
        self.values = Leaves(bot.weights)
        self.known: dict[tuple[int, int], np.ndarray] = {}
        self.asked: set[int] = set()

    def forget(self) -> None:
        self.known.clear(), self.asked.clear()

    def features(self, view: PublicView, offers: Sequence[int]) -> dict[tuple[int, int], np.ndarray]:
        new = [i for i in offers if i not in self.asked]
        if new:
            self.known.update(super().features(view, new))
            self.asked.update(new)
        rows = {k: row.copy() for k, row in self.known.items() if k[0] in offers}
        for row in rows.values():
            row[7] = len(view.offers)
        return rows


class FastOfferSearch(OfferSearch):
    """``OfferSearch`` for less time. A small network ranks where turns end, and the full one sees only the best of them.

    The turns found for a hand while ranking the exchanges are used again when an exchange is compared by rollouts. When an
    offer is refused nothing but the list of offers changes, so everything found stays good for the next one.
    """
    ranked = 48  # positions the full network sees while ranking exchanges
    alone = 10  # and when only one hand is in question
    asked, tried, kept = 10, 4, 2
    offer_worlds = 5

    def __init__(self, bot: SearchBot, mode: str, settings: dict | None, ask: Ask | None = None):
        super().__init__(bot, mode, settings, ask or FastReplies(bot, Negotiator(bot, mode, settings).policy))
        self.values = Leaves(bot.weights)
        with np.load(RANKER) as data:
            self.weights, self.bias, self.last = (data[k].astype(np.float32) for k in ("first", "bias", "last"))
        self.weights = np.ascontiguousarray(self.weights.T)
        self.position: PublicView | None = None
        self.refused: set[int] = set()
        self.found: dict[tuple, list[tuple[int, ...]]] = {}  # our hand -> its best turns
        self.best: dict[tuple, float] = {}  # our hand -> the value of the best one, where ranking found any
        self.scored: dict[tuple, dict[int, float]] = {}

    def _look(self, view: PublicView) -> None:
        """Forget what was found in another position, or in this one once more offers had been refused."""
        plain = replace(settled(view), offers=())
        if plain != self.position or not self.refused <= set(view.offers):
            self.position = plain
            self.found.clear(), self.best.clear(), self.scored.clear()
            if isinstance(self.ask, FastReplies):
                self.ask.forget()
        self.refused = set(view.offers)

    def rank(self, x: np.ndarray) -> np.ndarray:
        used = np.flatnonzero(x.any(0))
        return np.maximum(x.take(used, 1) @ self.weights.take(used, 0) + self.bias, 0) @ self.last

    def _best(self, hands: Sequence[PublicView], count: int) -> dict[tuple, float]:
        """The value of each hand's best turn, for the hands that have one among the ``count`` best ranked. Fills ``found``."""
        listed = [native.turns(view, self.limit, MAX_ACTIONS) for view in hands]
        leaves = np.concatenate([x for _, x in listed])
        plans = [(h, plan) for h, (some, _) in enumerate(listed) for plan in some]
        score = self.rank(leaves)
        own = np.argsort(-score[:len(listed[0][0])], kind="stable")[:self.alone]  # The first hand always gets its share.
        rest = np.argsort(-score, kind="stable")[:count]
        rows = np.unique(np.concatenate((own, rest)))
        values = self.values(leaves[rows])
        out: dict[tuple, float] = {}
        for i in np.argsort(-values, kind="stable"):
            h, plan = plans[rows[i]]
            hand = hands[h].resources
            out.setdefault(hand, float(values[i]))
            turns = self.found.setdefault(hand, [])
            if len(turns) < self.kept:
                turns.append(plan)
        return out

    def _turns(self, view: PublicView) -> tuple[list[tuple[int, ...]], float]:
        if view.resources not in self.found:
            self._best([view], self.alone)
        return self.found[view.resources], 0.  # Only the ranking in ``gains`` needs the value.

    def gains(self, view: PublicView, moves: Sequence[int]) -> dict[int, float]:
        p = view.player
        holder = max((q for q in range(view.num_players) if q != p), key=view.resource_counts.__getitem__)
        now, hands = settled(view), {}
        for i in moves:
            if i >= A.OFFER and i not in view.offers:
                g, n, t, m = terms(i)
                if 19 - view.bank[t] - view.resources[t] >= m and view.resource_counts[holder] >= m:
                    hand = list(view.resources)
                    hand[g] -= n
                    hand[t] += m
                    hands[i] = tuple(hand)
        if not hands:
            return {}
        if not self.best:
            first = {hand: i for i, hand in reversed(hands.items()) if hand != now.resources}
            self.best = self._best([now, *(settled(view, i, holder) for i in first.values())], self.ranked)
        base = self.best[now.resources]
        gains = {i: self.best[hand] - base for i, hand in hands.items() if self.best.get(hand, 0.) > base}
        return {i: gains[i] for i in sorted(gains, key=gains.get, reverse=True)}

    def _scores(self, view: PublicView, offer: int, partners: Sequence[int], worlds: int) -> dict[int, float]:
        key = offer, tuple(partners), worlds
        if key not in self.scored:
            self.scored[key] = super()._scores(view, offer, partners, worlds)
        return self.scored[key]

    def propose(self, view: PublicView, moves: Sequence[int], fallback: int) -> int:
        self._look(view)
        return super().propose(view, moves, fallback)

    def respond(self, view: PublicView, moves: Sequence[int]) -> int:
        if view.turn_player == view.player:
            self._look(view)
        return super().respond(view, moves)
