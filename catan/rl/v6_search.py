"""Scored roots for the draft/forecast serving presets. No torch in workers."""
from random import Random

import numpy as np

from catan.engine import ACTION_SPACE_SIZE, Game, Phase, PublicView
from .draft import opening_scores
from .encode import TO_ENGINE, encode
from .forecast import PATHS, _Dice, _paths, _widen
from .rollout import predict
from .search import SearchBot, SearchConfig, determinize
from .tree import Choice, plan

ALWAYS = (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD, Phase.ROBBER)


def distribution(seat: int, moves: list[int], scores: np.ndarray,
                 temperature: float) -> np.ndarray:
    """Convert engine-indexed shortlist scores to a relative policy target."""
    mass = np.exp((scores - scores.max()) / temperature)
    target = np.zeros(ACTION_SPACE_SIZE, np.float32)
    target[moves] = mass / mass.sum()
    return target[TO_ENGINE[seat]]


def _evaluate(bot: SearchBot, totals: np.ndarray, leaves: list[np.ndarray],
              indices: list[int], divisor: int) -> None:
    if leaves:
        mask = np.ones((len(leaves), ACTION_SPACE_SIZE), bool)
        _, values = predict(bot.weights, np.stack(leaves), mask)
        np.add.at(totals, indices, values / divisor)


def _opening(bot: SearchBot, view: PublicView, moves: list[int], rng: Random,
             prior: dict[int, float]) -> tuple[list[int], np.ndarray]:
    # forecast.forecast exposes only the argmax. Retain the same shortlist,
    # order of random draws, paired dice and batched leaf evaluations here.
    scores = opening_scores(view, moves, prior)
    balanced = bot.config.balanced_opening
    if not (bot.config.forecast or balanced):
        return moves, scores
    shortlist = np.argsort(-scores, kind="stable")[:7]
    if balanced:
        shortlist = _widen(view, moves, shortlist)
        rng.seed(f"{rng.getrandbits(128)}:{view.board.numbers}:{view.board.resources}")
    options = [moves[i] for i in shortlist]
    p, samples = view.player, PATHS if balanced else bot.config.samples
    estimates = np.zeros(len(options))
    planner = SearchBot(bot.weights, SearchConfig(draft=True))
    leaves, indices = [], []
    for rival in (planner, bot.fast):
        world = determinize(view, rng)
        seeds = [rng.getrandbits(128) for _ in range(samples)]
        paths = _paths(rng, 13 + p) if balanced else []
        for j, move in enumerate(options):
            draft = world.clone()
            draft.step(move)
            while draft.state.turn == 0:
                actor = planner if draft.current_player == p else rival
                draft.step(actor.act(draft, draft.legal_actions()))
            for k, seed in enumerate(seeds):
                sim = draft.clone()
                sim.state.rng.seed(seed)
                sim.state.rng.shuffle(sim.state.dev_deck)
                bot._advance(sim, p, 13 + p, _Dice(paths[k]) if balanced else Random(seed))
                if sim.is_over:
                    estimates[j] += sim.winner == p
                else:
                    indices.append(j)
                    leaves.append(encode(sim.state.public_view(p)).flat())
    _evaluate(bot, estimates, leaves, indices, 1)
    weight = .004 if balanced == "light_prior" else .008
    return options, estimates / (2 * samples) + weight * scores[shortlist]


def _rollout(bot: SearchBot, view: PublicView, moves: list[int], rng: Random,
             prior: dict[int, float]) -> tuple[list[int], np.ndarray]:
    cfg, p = bot.config, view.player
    ranked = sorted(moves, key=prior.__getitem__, reverse=True)
    if view.phase == Phase.DISCARD:
        return ranked[:1], np.ones(1)
    candidates = ranked[:cfg.top_k]
    baseline = bot.fast.choose(view, moves)
    if baseline not in candidates:
        candidates.append(baseline)
    if view.my_vp >= 8:
        world = determinize(view, rng)
        for move in moves:
            if move == 3 or 5 <= move < 185:
                trial = world.clone()
                trial.step(move)
                if trial.winner == p:
                    return [move], np.ones(1)
    scores = np.array([cfg.prior * (prior[i] + .5 * (i == baseline)) for i in candidates])
    totals = np.zeros_like(scores) if cfg.adaptive else scores
    divisor = 1 if cfg.adaptive else cfg.samples

    def sample(active: list[int], count: int) -> None:
        leaves, indices = [], []
        for _ in range(count):
            world = determinize(view, rng)
            seed = rng.getrandbits(128) if cfg.adaptive else None
            for j in active:
                sim = world.clone()
                dice = Random(seed) if seed is not None else None
                move = candidates[j]
                if dice is not None and move == 0:
                    sim.state.rng, dice = dice, sim.state.rng
                    sim.step(move)
                    sim.state.rng, dice = dice, sim.state.rng
                else:
                    sim.step(move)
                bot._advance(sim, p, view.turn + 4 * cfg.rounds, dice)
                if sim.is_over:
                    totals[j] += (sim.winner == p) / divisor
                else:
                    leaves.append(encode(sim.state.public_view(p)).flat())
                    indices.append(j)
        _evaluate(bot, totals, leaves, indices, divisor)

    initial = (cfg.samples + 1) // 2 if cfg.adaptive else cfg.samples
    sample(list(range(len(candidates))), initial)
    if not cfg.adaptive:
        return candidates, scores
    # The second stage ranks finalists only. A sole survivor wins the
    # first stage outright, so keep the full first-stage distribution.
    first = scores + totals / initial
    close = np.flatnonzero(first >= first.max() - .045).tolist()
    if len(close) == 1:
        return candidates, first
    sample(close, 2 * cfg.samples - initial)
    return [candidates[i] for i in close], scores[close] + totals[close] / (2 * cfg.samples)


def choose(bot: SearchBot, game: Game, moves: list[int], searched: bool,
           temperature: float = .045) -> Choice:
    """Play the greedy action, retaining the distribution when search ranks moves."""
    p, cfg = game.current_player, bot.config
    view = game.state.public_view(p)
    action = None
    if searched and cfg.endgame:
        from .endgame import tactic
        action = tactic(view, moves, defend=cfg.endgame != "finish_only")
    if action is None and searched and cfg.worlds:
        return plan(bot, view, moves)
    order = TO_ENGINE[p]
    absolute = np.zeros(ACTION_SPACE_SIZE, bool)
    absolute[moves] = True
    mask, x = absolute[order], encode(view).flat()
    if action is None and searched and view.phase in (Phase.SETUP_ROAD, Phase.FREE_ROAD, Phase.ROBBER):
        if cfg.draft and view.phase == Phase.ROBBER:
            from .tree import _robber
            action = _robber(view, moves)
        else:
            action = bot.fast.choose(view, moves)
    if action is not None:
        return Choice(action, x, mask, (order == action).astype(np.float32))
    logits, _ = predict(bot.weights, x[None], mask[None])
    if not searched:
        action = int(order[logits.argmax()])
        return Choice(action, x, mask, (order == action).astype(np.float32))
    prob = np.exp(logits[0] - logits.max())
    prior = dict(zip(order, (prob / prob.sum()).tolist()))
    rng = Random(cfg.seed + 100 * view.turn + view.setup_index * 4 + p)
    rank = _opening if view.phase == Phase.SETUP_SETTLEMENT else _rollout
    options, scores = rank(bot, view, moves, rng, prior)
    target = distribution(p, options, scores, temperature)
    return Choice(options[int(scores.argmax())], x, mask, target)
