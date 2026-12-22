"""Bounded serving parameters in units of one initial SPSA perturbation."""
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from catan.bots.heuristic import CITY, DEV, ROAD, SETTLEMENT, _Position, _leader
from catan.engine import PublicView, actions as A
from .league import Player
from .search import JointSearch, SearchBot
from .trade_search import POLICIES, _gap, _prospects
from .trade_search_value import paired, terms
from .trading import TradeBot
from .v6_play import _bot

SOURCE = Path("checkpoints/v6a-trader/best.pt")
DIGEST = "c0ce3b8f2ac05c8c6056a59b01fedff3fa9baafa81d36f1ee34601dc49fc4e6b"
BASE = POLICIES["selective"]


@dataclass(frozen=True)
class Scale:
    center: float
    step: float
    integer: bool = False

    def decode(self, x: float) -> float:
        if not -2 <= x <= 2:
            raise ValueError("Parameter out of bounds")
        value = self.center + self.step * x
        return round(value) if self.integer else round(value, 10)


TRADE = {
    "margin": Scale(BASE.margin, .009),
    "risk": Scale(BASE.risk, .27),
    "danger": Scale(.15, .075),
    "allowance": Scale(.018, .012),
    "partner": Scale(.35, .175),
    "deficit": Scale(.004, .002),
    "worlds": Scale(6, 1, True),
    "limit": Scale(8, 1, True),
    "floor": Scale(.35, .175),
    "retry": Scale(.5, .25),
    "income": Scale(.1, .1),
    "dev": Scale(5., 2.),
    "road": Scale(2., 1.),
}
PLAN = {
    "prior": Scale(.08, .035),
    "temperature": Scale(1., .3),
    "close_gap": Scale(.045, .02),
    "draft_weight": Scale(.008, .004),
    "defense_vp": Scale(8, 1, True),
}
SCALES = TRADE | PLAN


def parameters(point: dict[str, float]) -> dict:
    if point.keys() - SCALES.keys():
        raise ValueError("Unexpected parameter")
    return {k: scale.decode(point.get(k, 0.)) for k, scale in SCALES.items()}


class TunedNegotiator:
    """Selective scoring with adjustable prices. Simulations stay in trade_search*."""

    def __init__(self, planner: SearchBot, params: dict):
        self.bot = planner
        self.cfg = params

    def respond(self, view: PublicView, moves: Sequence[int]) -> int:
        c = self.cfg
        reply = view.player != view.turn_player
        if reply and (A.ACCEPT not in moves or view.visible_vp[view.turn_player] >= c["limit"]):
            return A.DECLINE
        action, best = A.CANCEL, 0.
        for q, (ours, theirs) in paired(self.bot, view, c["worlds"]).items():
            lead = max(0, view.visible_vp[q] - view.my_vp)
            weight = c["risk" if reply else "partner"] + c["danger"] * lead
            price = weight * max(0., theirs)
            if reply:
                return A.ACCEPT if ours > c["margin"] + price else A.DECLINE
            if A.CONFIRM + q in moves and (view.visible_vp[q] < c["limit"] or view.my_vp >= 9):
                net = ours + c["allowance"] - price - c["deficit"] * lead
                if net > best:
                    action, best = A.CONFIRM + q, net
        return action

    def propose(self, view: PublicView, moves: Sequence[int], fallback: int) -> int:
        c = self.cfg
        bank = A.TRADE <= fallback < A.ROBBER
        saving = fallback == A.END_TURN
        if not saving:
            if view.my_vp >= 7 or not (bank or fallback == A.BUY_DEV or A.ROAD <= fallback < A.SETTLEMENT):
                return fallback
        if (_leader(view, view.player) or len(view.offers) >= A.MAX_OFFERS
                or view.last_trade and view.last_trade.turn == view.turn):
            return fallback

        pos = _Position(view, self.bot.fast.weights)
        values = {CITY: 10., SETTLEMENT: 9., DEV: c["dev"], ROAD: c["road"]}
        goals = {cost: values[cost] for cost in pos.goals()
                 if (saving or bank or cost in (CITY, SETTLEMENT))
                 and 1 <= _gap(view.resources, cost) <= 2}
        if not goals:
            return fallback
        bids = {}
        for move in moves:
            if move < A.OFFER or move in view.offers:
                continue
            g, n, t, m = terms(move)
            if n != m or 19 - view.bank[t] - view.resources[t] < m:
                continue
            if bank and g == A.decode(fallback).a and n >= pos.rates[g]:
                continue
            hand = list(view.resources)
            hand[g] -= n
            hand[t] += m
            value = max((v for cost, v in goals.items() if not _gap(hand, cost)), default=None)
            if value is not None:
                bid = (value + c["income"] * (pos.income[g] - pos.income[t])
                       - .8 * (g >= 3) + .5 * (t >= 3))
                if bid > 0:
                    bids[move] = bid
        if not bids:
            return fallback
        options = sorted(bids, key=bids.get, reverse=True)[:5]
        probabilities = _prospects(view, self.bot, options)
        scores = {i: bids[i] * probabilities[i] for i in options}
        pick = max(scores, key=scores.get)
        return pick if scores[pick] > c["floor"] + c["retry"] * len(view.offers) else fallback


def build(player: Player, point: dict[str, float] | None) -> TradeBot:
    """None always uses the actual released policy. {} takes the v8 path."""
    weights = _bot(player).weights
    if point is None:
        return TradeBot(weights, player.search, trade_search="selective")
    c = parameters(point)
    search = JointSearch(**(asdict(player.search) | {k: c[k] for k in PLAN}))
    bot = TradeBot(weights, search)
    bot.negotiator = TunedNegotiator(bot.planner, c)
    return bot
