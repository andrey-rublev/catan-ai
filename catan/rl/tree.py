"""Bounded expectimax over public determinizations, with batched value leaves."""
from random import Random
from typing import NamedTuple

import numpy as np

from catan.engine import Game, Phase, PublicView
from .encode import TO_ENGINE, encode
from .rollout import predict
from .search import SearchBot, determinize


class Choice(NamedTuple):
    action: int
    x: np.ndarray
    mask: np.ndarray
    target: np.ndarray


def _robber(view: PublicView, moves: list[int]) -> int:
    # The incumbent leader is often sitting on a city and hidden points.
    strength = [vp + .4 * n for vp, n in zip(view.visible_vp, view.dev_counts)]

    def score(i: int) -> float:
        t, victim = divmod(i - 230, 5)
        victim -= 1
        b = view.board
        value = 0.
        for v in b.tile_vertices[t]:
            owner = view.owners[v]
            if owner == view.player:
                return -1000.
            if owner >= 0:
                value += view.buildings[v] * (strength[owner] / 5) ** 2
        value *= (6 - abs(7 - b.numbers[t])) * (.9, .9, 1., 1.3, 1.45, 0.)[b.resources[t]]
        return value + (10 + .25 * strength[victim] ** 2 if victim >= 0 else 0.)
    return max(moves, key=score)


def _children(bot: SearchBot, game: Game, p: int) -> list[Game]:
    """Expand a second own decision, including the option to save resources."""
    if game.is_over or game.current_player != p or game.state.turn_player != p:
        return [game]
    if game.state.phase not in (Phase.MAIN, Phase.FREE_ROAD, Phase.ROBBER):
        return [game]
    moves = game.legal_actions()
    best = bot.fast.act(game, moves)
    alternatives = [best]
    if 1 in moves and best != 1:
        alternatives.append(1)
    elif len(moves) > 1 and best == 1:
        purchase = next((i for i in moves if i == 2 or 77 <= i < 185), None)
        if purchase is not None:
            alternatives.append(purchase)
    out = []
    for i in alternatives:
        child = game.clone() if len(out) + 1 < len(alternatives) else game
        child.step(i)
        out.append(child)
    return out


def _scores(bot: SearchBot, view: PublicView, moves: list[int], prior: dict[int, float],
            rng: Random) -> tuple[list[int], np.ndarray]:
    cfg, p = bot.config, view.player
    base = bot.fast.choose(view, moves)
    ranked = sorted(moves, key=lambda i: prior[i] + .45 * (i == base), reverse=True)
    actions = ranked[:cfg.simulations]
    world = determinize(view, rng)
    if view.my_vp >= 8:
        for i in moves:
            if i == 3 or 5 <= i < 185:
                trial = world.clone()
                trial.step(i)
                if trial.winner == p:
                    return [i], np.ones(1)
    # Common random numbers across siblings. Max over own replies, then
    # average over worlds. Terminal outcomes bypass the evaluator.
    values = np.zeros((cfg.worlds, len(actions)))
    leaves, indices = [], []
    for k in range(cfg.worlds):
        if k:
            world = determinize(view, rng)
        for j, i in enumerate(actions):
            branch = world.clone()
            branch.step(i)
            for leaf in _children(bot, branch, p):
                if leaf.is_over:
                    if leaf.winner == p:
                        values[k, j] = 1.
                else:
                    leaves.append(encode(leaf.state.public_view(p)).flat())
                    indices.append((k, j))
    if leaves:
        mask = np.ones((len(leaves), TO_ENGINE.shape[1]), bool)
        _, estimates = predict(bot.weights, np.stack(leaves), mask)
        np.maximum.at(values, tuple(zip(*indices)), estimates)
    bias = [cfg.prior * (prior[i] + .45 * (i == base)) for i in actions]
    # Prefer compounding production. Penalize road spending when the
    # baseline recommends saving resources.
    for j, i in enumerate(actions):
        if 131 <= i < 185:
            bias[j] += .12
        elif 77 <= i < 131:
            bias[j] += .075
        elif 5 <= i < 77 and base == 1:
            bias[j] -= .055
        elif i == 3 and view.largest_army != p:
            bias[j] += .045
    return actions, (values.mean(axis=0) + bias) / .045


def plan(bot: SearchBot, view: PublicView, moves: list[int], *,
         noise: float = 0., explore: np.random.Generator | None = None) -> Choice:
    """Return a greedy engine move and a soft target in relative policy order."""
    p, cfg = view.player, bot.config
    order = TO_ENGINE[p]
    x = encode(view).flat()
    absolute = np.zeros(len(order), bool)
    absolute[moves] = True
    mask = absolute[order]
    logits, _ = predict(bot.weights, x[None], mask[None])
    prob = np.exp(logits[0] - logits.max())
    prob /= prob.sum()
    if noise and explore is not None:
        prob[mask] = (1 - noise) * prob[mask] + noise * explore.dirichlet(
            np.full(len(moves), .4))
    prior = dict(zip(order, prob.tolist()))
    if view.phase == Phase.SETUP_SETTLEMENT:
        best = bot._opening(view, moves, Random(cfg.seed), prior)
        scores = np.asarray([6. * (i == best) + prior[i] for i in moves])
    elif view.phase in (Phase.SETUP_ROAD, Phase.FREE_ROAD, Phase.ROBBER):
        best = _robber(view, moves) if view.phase == Phase.ROBBER else bot.fast.choose(view, moves)
        scores = np.asarray([4. * (i == best) + prior[i] for i in moves])
    else:
        rng = Random(cfg.seed + 100 * view.turn + view.setup_index * 4 + p)
        moves, scores = _scores(bot, view, moves, prior, rng)
    mass = np.exp(scores - scores.max())
    target = np.zeros_like(prob)
    target[moves] = mass / mass.sum()
    return Choice(moves[int(scores.argmax())], x, mask, target[order])
