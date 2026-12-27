"""Opt-in main-phase Knight and Monopoly plans for the native v11a-offers trader."""
from collections.abc import Sequence
from copy import copy
from dataclasses import fields
from random import Random

import numpy as np

from catan.engine import Game, Phase, PublicView, actions as A
from . import native, turn_plans as turns
from .endgame import tactic, winning_line
from .search import JointSearch, SearchBot, TurnSearch, determinize
from .trading import TradeBot
from .tree import _robber
from .turn_plans import Plan

STREAM = 2_830_000_500_000


def eligible(view: PublicView, moves: Sequence[int]) -> bool:
    return (view.phase == Phase.MAIN and view.pending_offer is None
            and (A.KNIGHT in moves or A.MONOPOLY in moves))


def prefixes(view: PublicView, moves: list[int]) -> list[Plan]:
    """Each nonempty haul, plus up to three public tile/victim choices."""
    result = [(i,) for i in moves if A.MONOPOLY <= i < A.PLENTY
              and view.resources[i - A.MONOPOLY] + view.bank[i - A.MONOPOLY] < 19]
    if A.KNIGHT in moves:
        # Robber legality depends only on seat counts and the board.
        sim = determinize(view, Random(STREAM))
        sim.step(A.KNIGHT)
        if sim.is_over:
            return [(A.KNIGHT,)]
        after, targets = sim.state.public_view(view.player), sim.legal_actions()
        if (forced := tactic(after, targets)) is not None:
            result.append((A.KNIGHT, forced))
        else:
            for _ in range(min(3, len(targets))):
                move = _robber(after, targets)
                targets.remove(move)
                result.append((A.KNIGHT, move))
    return result


def finish(bot: SearchBot, view: PublicView) -> Plan:
    """A pure decision on an observation. No access to the evaluation deal or its RNG."""
    if view.my_vp >= 7:
        moves = determinize(view, Random(STREAM)).legal_actions()
        if line := winning_line(view, moves):
            return line
    listed = native.turns(view, bot.config.plan_limit, turns.MAX_ACTIONS)
    if listed is None:
        return turns._shortlist(bot, view, turns._reach(view, bot.config.plan_limit), 1)[0]
    plans, leaves = listed
    return plans[0] if len(plans) == 1 else turns._best(bot, plans, leaves, 1)[0]


def contingent(bot: SearchBot, world: Game, prefix: Plan, cache: dict[PublicView, Plan]) -> Plan:
    """Observe the result on a copy. Native replay starts from the untouched theft stream."""
    sim = world.clone()
    for action in prefix:
        sim.step(action)
        if sim.is_over:
            return prefix
    view = sim.state.public_view(sim.current_player)
    if view not in cache:
        cache[view] = finish(bot, view)
    return prefix + cache[view]


def _card(line: Plan) -> bool:
    return bool(line) and (line[0] == A.KNIGHT or A.MONOPOLY <= line[0] < A.PLENTY)


def evaluate(bot: SearchBot, view: PublicView, arms: list[native.Arm], count: int,
             rng: Random, cache: dict[PublicView, Plan]) -> np.ndarray:
    """Paired worlds, one fixed root per column. Only the suffix can react to a theft."""
    end = view.turn + 4 * bot.config.rounds
    if not any(_card(line) for line, _ in arms):
        return turns.evaluate(bot, view, [line if close else turns.Usual(line[0])
                                          for line, close in arms], count, rng, end)
    rows, leaves = [], []
    world = None
    for _ in range(count):
        world = determinize(view, rng, like=world)
        dice = Random(rng.getrandbits(128)).getstate()
        lines = [(contingent(bot, world, line, cache), True) if _card(line) else (line, close)
                 for line, close in arms]
        _, winners, features = native.rollouts(world, lines, world.state.rng.getstate(), dice, view.player, end)
        rows.append(winners)
        if len(features):
            leaves.append(features)
    winners = np.asarray(rows)
    values = (winners == view.player).astype(float)
    if leaves:
        values[winners == -2] = turns._judge(bot, np.concatenate(leaves))
    return values


def choose(bot: SearchBot, view: PublicView, choice: int, cards: list[Plan]) -> Plan:
    """Give cards slots in Hard's successive halving, including when the incumbent is a card."""
    cfg = bot.config
    main = next((line for line in cards if line[0] == choice), (choice,))
    if _card(main) and main not in cards:  # A Monopoly for zero cards.
        main = (A.END_TURN,)
    others = [line for line in cards if line != main]
    others.extend(turns._candidates(bot, view, main[0])[:cfg.plan_keep - len(others)])
    left = [(main, _card(main)), *((line, True) for line in others)]
    rng = Random(STREAM + 4 * view.turn + view.player)
    cache: dict[PublicView, Plan] = {}
    rows = np.empty((0, len(left)))
    while len(left) > 1:
        final = len(left) <= 3
        n = cfg.plan_final if final else cfg.plan_worlds
        rows = np.concatenate((rows, evaluate(bot, view, left, n, rng, cache)))
        gain = rows[:, 1:] - rows[:, :1]
        mean = gain.mean(0)
        error = gain.std(0, ddof=1) / len(rows) ** .5
        if final:
            best = int(mean.argmax())
            if mean[best] > max(cfg.plan_lead, cfg.plan_errors * error[best]):
                return left[1 + best][0] or (A.END_TURN,)
            break
        if (mean + 2 * error < cfg.plan_lead).all():
            break
        keep = [0, *(1 + np.argsort(-mean, kind="stable")[:max(2, len(mean) // 2)])]
        left = [left[i] for i in keep]
        rows = rows[:, keep]
    return main


class ActionPlanner:
    """Interpose only on build search. Offers and replies retain their original planner."""

    def __init__(self, bot: SearchBot):
        if not isinstance(bot.config, TurnSearch) or not native.ready(bot):
            raise ValueError("Requires native turn search")
        self.bot = bot
        # Reuse the policy and adaptive race without running ordinary halving twice.
        self.first = copy(bot)
        self.first.config = self.first.joint = JointSearch(
            **{f.name: getattr(bot.config, f.name) for f in fields(JointSearch)})
        self.pending: tuple[PublicView, int] | None = None

    def act(self, game: Game, legal_actions: Sequence[int]) -> int:
        view = game.state.public_view(game.current_player)
        if self.pending and self.pending[0] == view and self.pending[1] in legal_actions:
            return self.pending[1]
        self.pending = None
        if not eligible(view, legal_actions):
            return self.bot.act(game, legal_actions)
        moves = list(legal_actions)
        if (forced := tactic(view, moves)) is not None:
            return forced
        cards = prefixes(view, moves)
        if not cards:
            return self.bot.act(game, moves)
        plan = choose(self.bot, view, self.first._usual(view, moves), cards)
        if plan[0] == A.KNIGHT and len(plan) == 2:
            # Match the next public snapshot, including trade history, without reading the real deal.
            from dataclasses import replace
            sim = determinize(view, Random(STREAM))
            sim.step(A.KNIGHT)
            expected = replace(sim.state.public_view(view.player), player_trades=view.player_trades,
                               offers=view.offers, last_trade=view.last_trade)
            self.pending = expected, plan[1]
        return plan[0]


def enable(trader: TradeBot) -> None:
    """Use on a fresh v11a-offers trader dedicated to one seat."""
    trader.planner = ActionPlanner(trader.planner)
