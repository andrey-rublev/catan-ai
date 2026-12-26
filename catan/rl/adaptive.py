"""Paired public rollouts with a deterministic second stage for close decisions."""
from random import Random

import numpy as np

from catan.engine import PublicView
from . import native
from .encode import encode
from .rollout import predict_values
from .search import SearchBot, determinize


def race(bot: SearchBot, view: PublicView, moves: list[int], bias: np.ndarray,
         rng: Random) -> int:
    p, cfg = view.player, bot.config
    end = view.turn + 4 * cfg.rounds
    totals = np.zeros(len(moves))
    compiled = native.ready(bot)

    def sample(active: list[int], count: int) -> None:
        leaves, indices = [], []
        if compiled:
            _, results, rows = native.sampled(view, [((moves[j],), False) for j in active], count, rng, end)
            leaves.extend(rows)
            for winners in results:
                for j, winner in zip(active, winners):
                    if winner == -2:
                        indices.append(j)
                    else:
                        totals[j] += winner == p
            count = 0
        for _ in range(count):
            world = determinize(view, rng)
            dice_seed = rng.getrandbits(128)
            for j in active:
                sim = world.clone()
                dice = Random(dice_seed)
                if moves[j] == 0:
                    sim.state.rng, dice = dice, sim.state.rng
                    sim.step(0)
                    sim.state.rng, dice = dice, sim.state.rng
                else:
                    sim.step(moves[j])
                bot._advance(sim, p, end, dice)
                if sim.is_over:
                    totals[j] += sim.winner == p
                else:
                    indices.append(j)
                    leaves.append(encode(sim.state.public_view(p)).flat())
        if leaves:
            np.add.at(totals, indices, predict_values(bot.weights, np.stack(leaves)))

    initial = (cfg.samples + 1) // 2
    sample(list(range(len(moves))), initial)
    scores = bias + totals / initial
    gap = bot.joint.close_gap if bot.joint else .045
    close = np.flatnonzero(scores >= scores.max() - gap).tolist()
    if len(close) == 1:
        return moves[close[0]]
    sample(close, 2 * cfg.samples - initial)
    return moves[max(close, key=lambda j: bias[j] + totals[j] / (2 * cfg.samples))]
