"""Optional negotiation for the legacy four-seat planner. No live Game access."""
from dataclasses import dataclass, replace
from random import Random
from typing import Sequence

from catan.bots.heuristic import CITY, DEV, ROAD, SETTLEMENT, _Position, _leader, _value
from catan.engine import PublicView, actions as A
from .search import SearchBot
from .trade_search_value import paired, terms


@dataclass(frozen=True)
class Policy:
    margin: float
    risk: float
    premium: bool


@dataclass(frozen=True)
class NegotiationSettings(Policy):
    # Keep the three-field Policy serialized by existing trade gates unchanged.
    danger: float = .15
    allowance: float = .018
    partner: float = .35
    deficit: float = .004
    worlds: int = 6
    limit: int = 8
    floor: float = .35
    retry: float = .5
    income: float = .1
    dev: float = 5.
    road: float = 2.


POLICIES = {
    "selective": Policy(.012, .55, False),
    "active": Policy(.004, .25, True),
}


def _gap(hand: Sequence[int], cost: tuple[int, ...]) -> int:
    return sum(max(0, c - h) for c, h in zip(cost, hand))


def _prospects(view: PublicView, bot: SearchBot, offers: list[int]) -> dict[int, float]:
    """Frequency that at least one simulated hand would take each offer."""
    pool = [r for r in range(5) for _ in range(19 - view.resources[r] - view.bank[r])]
    rivals = []
    for q, count in enumerate(view.resource_counts):
        if q != view.player and count:
            # Only public structures and deck size affect build eligibility.
            goals = _Position(replace(view, player=q), bot.fast.weights).goals()
            rivals.append((count, goals))
    rng = Random(bot.config.seed + view.turn * 100 + view.player)
    hits = dict.fromkeys(offers, 0)
    bundles = [(i, *terms(i)) for i in offers]
    samples = 12
    for _ in range(samples):
        rng.shuffle(pool)
        start = 0
        taken = set()
        for count, goals in rivals:
            cards = pool[start:start + count]
            start += count
            hand = [cards.count(r) for r in range(5)]
            before = _value(hand, goals)
            for i, g, n, t, m in bundles:
                if hand[t] < m or i in taken:
                    continue
                hand[g] += n
                hand[t] -= m
                if _value(hand, goals) > before:
                    taken.add(i)
                hand[t] += m
                hand[g] -= n
        for i in taken:
            hits[i] += 1
    return {i: count / samples for i, count in hits.items()}


class Negotiator:
    def __init__(self, bot: SearchBot, mode: str, settings: dict | None = None):
        self.bot = bot
        if mode == "tuned":
            if settings is None:
                raise ValueError("Missing trade_settings")
            self.policy = NegotiationSettings(
                premium=False, **{k: v for k, v in settings.items() if k != "version"}
            )
        else:
            named = POLICIES[mode]
            self.policy = NegotiationSettings(named.margin, named.risk, named.premium)

    def respond(self, view: PublicView, moves: Sequence[int]) -> int:
        owner = view.turn_player
        c = self.policy
        if owner != view.player:
            if A.ACCEPT not in moves or view.visible_vp[owner] >= c.limit:
                return A.DECLINE
            gain, rival = paired(self.bot, view, c.worlds)[owner]
            risk = c.risk + c.danger * max(0, view.visible_vp[owner] - view.my_vp)
            return (A.ACCEPT if gain > c.margin + risk * max(0., rival)
                    else A.DECLINE)

        best, choice = 0., A.CANCEL
        for q, (gain, rival) in paired(self.bot, view, c.worlds).items():
            if A.CONFIRM + q not in moves or view.visible_vp[q] >= c.limit and view.my_vp < 9:
                continue
            # Our offers already complete a build. Discount noisy small negatives,
            # but cancel if simulation finds a substantial reversal.
            danger = max(0, view.visible_vp[q] - view.my_vp)
            score = gain + c.allowance - (c.partner + c.danger * danger) * max(0., rival) - c.deficit * danger
            if score > best:
                best, choice = score, A.CONFIRM + q
        return choice

    def propose(self, view: PublicView, moves: Sequence[int], fallback: int) -> int:
        # The response model rejects the public leader. Preserve scoring
        # placements, special cards and any late finish already being attempted.
        passing = fallback == A.END_TURN
        banking = A.TRADE <= fallback < A.ROBBER
        if (_leader(view, view.player) or len(view.offers) >= A.MAX_OFFERS
                or (view.last_trade and view.last_trade.turn == view.turn)
                or (not passing and (view.my_vp >= 7 or not (
                    banking or fallback == A.BUY_DEV or A.ROAD <= fallback < A.SETTLEMENT)))):
            return fallback
        pos = _Position(view, self.bot.fast.weights)
        hand = view.resources
        goals = [cost for cost in pos.goals() if 1 <= _gap(hand, cost) <= 2
                 and (passing or banking or cost in (CITY, SETTLEMENT))]
        if not goals:
            return fallback
        c = self.policy
        values = {CITY: 10., SETTLEMENT: 9., DEV: c.dev, ROAD: c.road}
        gains = {}
        for move in moves:
            if move < A.OFFER or move in view.offers:
                continue
            g, n, t, m = terms(move)
            if (m > n or (n > m and not self.policy.premium)
                    or 19 - view.bank[t] - hand[t] < m):
                continue
            after = list(hand)
            after[g] -= n
            after[t] += m
            for cost in goals:
                if _gap(after, cost):
                    continue
                # Increment above saving for this build or spending at the bank.
                # A productive surplus is cheaper to replace.
                gain = (values[cost] - 3 * (n - m) + c.income * (pos.income[g] - pos.income[t])
                        - .8 * (g >= 3) + .5 * (t >= 3))
                if banking and g == A.decode(fallback).a and n >= pos.rates[g]:
                    continue
                if gain > 0:
                    gains[move] = max(gain, gains.get(move, 0.))
        if not gains:
            return fallback
        shortlist = sorted(gains, key=gains.get, reverse=True)[:5]
        chance = _prospects(view, self.bot, shortlist)
        expected = {i: chance[i] * gains[i] for i in shortlist}
        best = max(expected, key=expected.get)
        return best if expected[best] > c.floor + c.retry * len(view.offers) else fallback
