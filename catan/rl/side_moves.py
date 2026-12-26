"""Compare robber targets and discards by rollouts, where the planner uses a formula and a network's first pick."""
from functools import partial
from random import Random

import numpy as np

from catan.engine import Game, Phase, PublicView
from .encode import encode
from .rollout import predict_values
from .search import SearchBot, determinize
from .turn_plans import clear_leader

PHASES = (Phase.ROBBER, Phase.DISCARD)


def _step(move: int, sim: Game) -> None:
    sim.step(move)


def improve(bot: SearchBot, view: PublicView, moves: list[int], choice: int) -> int:
    """``better_move`` with a random stream that depends on the public view only."""
    return better_move(bot, view, moves, choice, Random(f"side:{view.turn}:{view.player}:{sum(view.resources)}"))


def better_move(bot: SearchBot, view: PublicView, moves: list[int], choice: int, rng: Random) -> int:
    """The move that clearly beats ``choice``, or ``choice``. Uses the whole-turn budget of ``bot``."""
    others = [i for i in moves if i != choice]
    keep = bot.config.plan_keep
    if len(others) > keep:  # The network alone picks the ones worth a rollout.
        root, leaves = determinize(view, rng), []
        for move in others:
            sim = root.clone()
            sim.step(move)
            leaves.append(encode(sim.state.public_view(view.player)).flat())
        order = np.argsort(-predict_values(bot.weights, np.stack(leaves), skip_zeros=True), kind="stable")
        others = [others[i] for i in order[:keep]]
    best = clear_leader(bot, view, choice, [partial(_step, move) for move in others], rng)
    return choice if best is None else others[best]
