"""Rerank plausible opening moves by simulating the draft and early production."""
from random import Random
from typing import Sequence

import numpy as np

from catan.engine import ACTION_SPACE_SIZE, PublicView
from .draft import opening_scores
from .encode import encode
from .rollout import predict
from .search import SearchBot, SearchConfig, determinize


def forecast(bot: SearchBot, view: PublicView, moves: Sequence[int], rng: Random,
             prior: dict[int, float]) -> int:
    """Try both draft-aware and greedy tables with shared dice and deck orders."""
    p = view.player
    scores = opening_scores(view, moves, prior)
    shortlist = np.argsort(-scores, kind="stable")[:7]
    estimates = np.zeros(len(shortlist))
    planner = SearchBot(bot.weights, SearchConfig(draft=True))
    leaves, indices = [], []
    # Once seated, condition only on the current public snapshot. Future
    # opponents see their own simulated observations, never the real game.
    for rival in (planner, bot.fast):
        world = determinize(view, rng)
        seeds = [rng.getrandbits(128) for _ in range(bot.config.samples)]
        for j, idx in enumerate(shortlist):
            draft = world.clone()
            draft.step(moves[idx])
            while draft.state.turn == 0:
                actor = planner if draft.current_player == p else rival
                draft.step(actor.act(draft, draft.legal_actions()))
            for seed in seeds:
                sim = draft.clone()
                sim.state.rng.seed(seed)
                sim.state.rng.shuffle(sim.state.dev_deck)
                bot._advance(sim, p, 13 + p, Random(seed))
                if sim.is_over:
                    estimates[j] += sim.winner == p
                else:
                    indices.append(j)
                    leaves.append(encode(sim.state.public_view(p)).flat())
    if leaves:
        mask = np.ones((len(leaves), ACTION_SPACE_SIZE), bool)
        _, values = predict(bot.weights, np.stack(leaves), mask)
        np.add.at(estimates, indices, values)
    combined = estimates / (2 * bot.config.samples) + .008 * scores[shortlist]
    return moves[int(shortlist[combined.argmax()])]
