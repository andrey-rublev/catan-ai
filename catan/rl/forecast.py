"""Rerank plausible opening moves by simulating the draft and early production."""
from random import Random
from typing import Sequence, TypeVar

import numpy as np

from catan.engine import ACTION_SPACE_SIZE, PublicView
from catan.engine.actions import SETTLEMENT
from .draft import opening_scores
from .encode import encode
from .rollout import predict
from .search import SearchBot, SearchConfig, _income, determinize


T = TypeVar("T")
PATHS = 12


class _Dice(Random):
    """Supply indices into the engine's ordered two-dice outcome table."""

    def __init__(self, indices: list[int]):
        super().__init__(0)
        self.indices = iter(indices)

    def choice(self, seq: Sequence[T]) -> T:
        if len(seq) != 36:
            raise ValueError("Expected the two-dice roll table")
        return seq[next(self.indices)]


def _paths(rng: Random, turns: int) -> list[list[int]]:
    """Spread each group of three adjacent quantiles across three rolls."""
    order = sorted(range(36), key=lambda i: i // 6 + i % 6)
    paths: list[list[int]] = [[] for _ in range(PATHS)]
    for _ in range(0, turns, 3):
        groups = [rng.sample(order[i:i+3], 3) for i in range(0, 36, 3)]
        for column in zip(*groups):
            for path, outcome in zip(paths, rng.sample(column, PATHS)):
                path.append(outcome)
    return paths


def _widen(view: PublicView, moves: Sequence[int], shortlist: np.ndarray) -> np.ndarray:
    """Give productive inland sites a chance even if the draft predicts a bad return."""
    def production(i: int) -> float:
        wood, brick, wool, grain, ore = _income(view, moves[i] - SETTLEMENT)
        return wood + brick + 1.1 * wool + 1.55 * grain + 1.7 * ore

    remaining = sorted((i for i in range(len(moves)) if i not in shortlist),
                       key=production, reverse=True)
    return np.asarray([*shortlist, *remaining[:3]])


def forecast(bot: SearchBot, view: PublicView, moves: Sequence[int], rng: Random,
             prior: dict[int, float]) -> int:
    """Try both draft-aware and greedy tables with shared dice and deck orders."""
    p = view.player
    scores = opening_scores(view, moves, prior)
    shortlist = np.argsort(-scores, kind="stable")[:7]
    balanced = bot.config.balanced_opening
    if balanced:
        shortlist = _widen(view, moves, shortlist)
        # Change the order of rolls across boards without accessing the game RNG.
        rng.seed(f"{rng.getrandbits(128)}:{view.board.numbers}:{view.board.resources}")
    samples = PATHS if balanced else bot.config.samples
    estimates = np.zeros(len(shortlist))
    planner = SearchBot(bot.weights, SearchConfig(draft=True))
    leaves, indices = [], []
    # Once seated, condition only on the current public snapshot. Future
    # opponents see their own simulated observations, never the real game.
    for rival in (planner, bot.fast):
        world = determinize(view, rng)
        seeds = [rng.getrandbits(128) for _ in range(samples)]
        paths = _paths(rng, 13 + p) if balanced else []
        for j, idx in enumerate(shortlist):
            draft = world.clone()
            draft.step(moves[idx])
            while draft.state.turn == 0:
                actor = planner if draft.current_player == p else rival
                draft.step(actor.act(draft, draft.legal_actions()))
            for k, seed in enumerate(seeds):
                sim = draft.clone()
                sim.state.rng.seed(seed)
                sim.state.rng.shuffle(sim.state.dev_deck)
                dice = _Dice(paths[k]) if balanced else Random(seed)
                bot._advance(sim, p, 13 + p, dice)
                if sim.is_over:
                    estimates[j] += sim.winner == p
                else:
                    indices.append(j)
                    leaves.append(encode(sim.state.public_view(p)).flat())
    if leaves:
        mask = np.ones((len(leaves), ACTION_SPACE_SIZE), bool)
        _, values = predict(bot.weights, np.stack(leaves), mask)
        np.add.at(estimates, indices, values)
    draft_weight = .004 if balanced == "light_prior" else .008
    combined = estimates / (2 * samples) + draft_weight * scores[shortlist]
    return moves[int(shortlist[combined.argmax()])]
