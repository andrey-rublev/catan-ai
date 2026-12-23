"""Compare whole turns, from public information, where the planner compares single actions."""
from random import Random

import numpy as np

from catan.engine import ACTION_SPACE_SIZE, Game, Phase, PublicView, actions as A
from .encode import encode
from .rollout import predict
from .search import SearchBot, TurnSearch, determinize

MAX_ACTIONS = 4
MAX_PLANS = 400
Plan = tuple[int, ...]


def _plannable(move: int) -> bool:
    """Bank trades, builds, purchases, plenty and free roads.

    Knights and monopoly have results that depend on hidden hands, so no fixed plan can follow them.
    """
    return (move in (A.BUY_DEV, A.ROAD_BUILDING) or A.ROAD <= move < A.DISCARD
            or A.PLENTY <= move < A.ROBBER or A.SINGLE_PLENTY <= move < A.ACTION_SPACE_SIZE)


def position(game: Game) -> tuple:
    """What the acting seat has reached. Order of actions and the bought card do not matter."""
    s, p = game.state, game.current_player
    return (tuple(s.resources[p]), tuple(s.owners), tuple(s.buildings), tuple(s.roads),
            len(s.dev_deck), s.dev_played, s.free_roads, s.phase)


def plans(view: PublicView, limit: int = MAX_PLANS, depth: int = MAX_ACTIONS) -> list[Plan]:
    """Shortest route to each distinct position, breadth first. The empty plan ends the turn."""
    if view.phase != Phase.MAIN:
        raise ValueError("Expected a main phase")
    root = determinize(view, Random(0))
    seen = {position(root)}
    found: list[Plan] = [()]
    layer: list[tuple[Plan, Game]] = [((), root)]
    for _ in range(depth):
        following = []
        for plan, game in layer:
            for move in game.legal_actions():
                if not _plannable(move):
                    continue
                trial = game.clone()
                trial.step(move)
                key = (*position(trial), trial.is_over)
                if key in seen:
                    continue
                seen.add(key)
                line = (*plan, move)
                # A free road that is still owed leaves the turn unfinished.
                if trial.is_over or trial.state.phase == Phase.MAIN:
                    found.append(line)
                    if len(found) >= limit:
                        return found
                if not trial.is_over:
                    following.append((line, trial))
        layer = following
    return found


def play(game: Game, plan: Plan) -> None:
    """Carry out a plan and pass. A bought point can end the game early."""
    for move in (*plan, A.END_TURN):
        if game.is_over:
            return
        game.step(move)


def reached(sim: Game) -> tuple:
    s = sim.state
    return (*map(tuple, s.resources), *map(tuple, s.dev_cards), tuple(s.owners), tuple(s.buildings),
            tuple(s.roads), tuple(s.dev_deck), s.robber, s.phase, tuple(s.knights))


def evaluate(bot: SearchBot, view, arms: list, worlds: int, rng: Random, end: int) -> np.ndarray:
    """Win value per world (row) and arm (column) on shared hidden cards and dice."""
    p = view.player
    out = np.zeros((worlds, len(arms)))
    leaves, where = [], []
    for w in range(worlds):
        world, dice = determinize(view, rng), rng.getrandbits(128)
        same = {}
        for j, arm in enumerate(arms):
            sim = world.clone()
            arm(sim) if callable(arm) else play(sim, arm)
            key = reached(sim)
            if key in same:  # Identical turns share one continuation, so they differ by exactly zero.
                same[key].append(j)
                continue
            same[key] = [j]
            bot._advance(sim, p, end, Random(dice))
            if sim.is_over:
                out[w, j] = sim.winner == p
            else:
                leaves.append(encode(sim.state.public_view(p)).flat())
                where.append((w, j))
        for first, *rest in same.values():
            where += [(w, j, first) for j in rest]
    if leaves:
        _, values = predict(bot.weights, np.stack(leaves), np.ones((len(leaves), ACTION_SPACE_SIZE), bool))
        out[tuple(zip(*[x for x in where if len(x) == 2]))] = values
    for w, j, first in (x for x in where if len(x) == 3):
        out[w, j] = out[w, first]
    return out


def _shortlist(bot: SearchBot, view: PublicView, options: list[Plan], keep: int) -> list[Plan]:
    """Rank finished turns by the network alone, in one hidden world."""
    if len(options) <= keep:
        return options
    world, leaves = determinize(view, Random(0)), []
    for plan in options:
        sim = world.clone()
        for move in plan:
            if sim.is_over:
                break
            sim.step(move)
        leaves.append(encode(sim.state.public_view(view.player)).flat())
    _, values = predict(bot.weights, np.stack(leaves), np.ones((len(leaves), ACTION_SPACE_SIZE), bool))
    return [options[i] for i in np.argsort(-values, kind="stable")[:keep]]


def improve(bot: SearchBot, view: PublicView, choice: int, rng: Random) -> int:
    """Start a better whole turn, or keep the planner's choice unless a plan clearly leads."""
    cfg: TurnSearch = bot.config
    options = [plan for plan in plans(view, cfg.plan_limit) if plan or choice != A.END_TURN]
    left = _shortlist(bot, view, options, cfg.plan_keep)
    if not left:
        return choice

    def usual(sim: Game) -> None:
        sim.step(choice)  # HeuristicBot finishes this turn, as in the planner's own rollouts.

    end = view.turn + 4 * cfg.rounds
    first = evaluate(bot, view, [usual, *left], cfg.plan_worlds, rng, end)
    half = np.argsort(-first[:, 1:].mean(0), kind="stable")[:max(1, len(left) // 2)]
    left = [left[i] for i in half]
    rows = np.concatenate((first[:, [0, *(1 + half)]],
                           evaluate(bot, view, [usual, *left], cfg.plan_final, rng, end)))
    best = 1 + int(rows[:, 1:].mean(0).argmax())
    lead = rows[:, best] - rows[:, 0]
    error = lead.std(ddof=1) / len(lead) ** .5
    if lead.mean() <= max(cfg.plan_lead, cfg.plan_errors * error):
        return choice
    return (*left[best - 1], A.END_TURN)[0]
