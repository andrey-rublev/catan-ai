"""A late whole-turn final with two independent sources of paired evidence."""
from dataclasses import dataclass, fields, replace
from math import sqrt
from pathlib import Path
from random import Random

import numpy as np

from catan.engine import Phase, PublicView, actions as A
from catan.rl import native
from catan.rl.endgame import tactic
from catan.rl.portable import PortableBot
from catan.rl.search import JointSearch, JudgedOpeningSearch, SearchBot, TurnSearch
from catan.rl.trading import TradeBot
from catan.rl.turn_plans import Plan, Usual, _candidates, evaluate

BUDGETS = {
    "fast": (150, 8, 3, 12),
    "large": (400, 10, 8, 32),
    "huge": (400, 16, 16, 64),
    "deep": (400, 12, 12, 48),  # Hard since v11a-both
    "candidate": (200, 8, 4, 16),
}
WEIGHTS = (.25, .5, .75)
SHORT, FINISHES = 12, 32
Arm = Usual | Plan


def budget(config: TurnSearch, name: str) -> TurnSearch:
    limit, keep, worlds, final = BUDGETS[name]
    return replace(config, plan_limit=limit, plan_keep=keep, plan_worlds=worlds, plan_final=final)


def late(view: PublicView) -> bool:
    return view.my_vp >= 6 or max(view.visible_vp) >= 7


def action(arm: Arm) -> int:
    return arm.move if isinstance(arm, Usual) else (arm[0] if arm else A.END_TURN)


def finishes(view: PublicView, arms: list[Arm], count: int, rng: Random) -> np.ndarray:
    """Actual win indicators only. Each row uses the same deal, dice and steals."""
    lines = [((a.move,), False) if isinstance(a, Usual) else (a, True) for a in arms]
    same, winners, leaves = native.sampled(view, lines, count, rng, view.max_turns + 1, merge=True)
    if len(leaves):
        raise RuntimeError("Nonterminal result in finish batch")
    # Compiled rollouts leave duplicate columns at -2. Restore the original result.
    results = np.take_along_axis(np.asarray(winners), np.asarray(same), axis=1)
    if (results == -2).any():
        raise RuntimeError("Missing finish")
    return (results == view.player).astype(float)


def paired(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    delta = rows[:, 1:] - rows[:, :1]
    return delta.mean(0), delta.std(0, ddof=1) / sqrt(len(rows))


@dataclass
class Final:
    arms: list[Arm]
    short: np.ndarray
    long: np.ndarray
    control: np.ndarray | None

    def pick(self, cfg: TurnSearch, weight: float) -> Arm:
        if weight:
            a, sa = paired(self.short)
            b, sb = paired(self.long)
            mean = (1 - weight) * a + weight * b
            error = np.hypot((1 - weight) * sa, weight * sb)
        else:
            assert self.control is not None
            mean, error = paired(self.control)
        i = int(mean.argmax())
        return self.arms[i + 1 if mean[i] > max(cfg.plan_lead, cfg.plan_errors * error[i]) else 0]


class FinishPlanner(SearchBot):
    """Preserve the usual search everywhere except eligible main phases."""

    def __init__(self, base: SearchBot, weight: float, name: str = "candidate"):
        cfg = budget(base.config, name)
        super().__init__(base.main_policy, cfg)
        self.use_values(base.weights)
        self.weight = weight
        self.short = SHORT if name == "candidate" else cfg.plan_final
        # JointSearch stops immediately before the whole-turn comparison.
        plain = JointSearch(**{f.name: getattr(cfg, f.name) for f in fields(JointSearch)})
        self.single = SearchBot(self.main_policy, plain)
        self.single.use_values(self.weights)

    def final(self, view: PublicView, moves: list[int], *, control: bool = False) -> Final | int:
        cfg = self.config
        forced = tactic(view, moves, defense_vp=cfg.defense_vp)
        if forced is not None:
            return forced
        choice = self.single._usual(view, moves)
        plans = _candidates(self, view, choice)
        if not plans:
            return choice
        arms = [Usual(choice), *plans]
        end = view.turn + 4 * cfg.rounds
        rng = Random(f"next59:{cfg.seed}:{view.turn}:{view.player}")
        rows = np.empty((0, len(arms)))
        while len(arms) > 3:
            rows = np.concatenate((rows, evaluate(self, view, arms, cfg.plan_worlds, rng, end)))
            mean, error = paired(rows)
            if (mean + 2 * error < cfg.plan_lead).all():
                return choice
            keep = np.argsort(-mean, kind="stable")[:max(2, len(mean) // 2)]
            indices = [0, *(keep + 1)]
            arms = [arms[i] for i in indices]
            rows = rows[:, indices]

        short = np.concatenate((rows, evaluate(self, view, arms, self.short, rng, end)))
        # Fork before the extra control samples so measuring never changes the candidate.
        long = finishes(view, arms, FINISHES, Random(rng.getrandbits(128)))
        baseline = None
        if control:
            baseline = np.concatenate((short, evaluate(self, view, arms, SHORT, rng, end)))
        return Final(arms, short, long, baseline)

    def _usual(self, view: PublicView, moves: list[int]) -> int:
        if view.phase != Phase.MAIN or not late(view):
            return super()._usual(view, moves)
        result = self.final(view, moves)
        return result if isinstance(result, int) else action(result.pick(self.config, self.weight))


def make_bot(path: Path, name: str, weight: float | None = None) -> TradeBot:
    bot = PortableBot(path).trader
    base = bot.planner
    if (base is None or type(base.config) not in (TurnSearch, JudgedOpeningSearch) or base.main_policy is None or bot.negotiator is None
            or not native.ready(base)):
        raise ValueError("Need a trading dual-network TurnSearch checkpoint and matching native rollouts")
    if weight is None:
        base.config = base.joint = budget(base.config, name)
    else:
        bot.planner = bot.negotiator.bot = FinishPlanner(base, weight, "deep" if name == "deep" else "candidate")
    return bot
