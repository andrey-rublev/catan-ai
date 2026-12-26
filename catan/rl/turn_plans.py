"""Compare whole turns, from public information, where the planner compares single actions."""
from random import Random

import numpy as np

from catan.engine import Game, Phase, PublicView, actions as A
from catan.engine.game import _apply
from . import native
from .encode import encode
from .rollout import predict_values
from .search import SearchBot, TurnSearch, determinize

MAX_ACTIONS = 4
MAX_PLANS = 400
MOST_JUDGED = 64  # ends of turns the value network sees when a smaller one ranks them first
Plan = tuple[int, ...]


def _judge(bot: SearchBot, leaves: np.ndarray) -> np.ndarray:
    return bot.leaves(leaves) if bot.leaves else predict_values(bot.weights, leaves, skip_zeros=True)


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
    return [plan for plan, _ in _reach(view, limit, depth)]


def _reach(view: PublicView, limit: int, depth: int = MAX_ACTIONS) -> list[tuple[Plan, Game]]:
    """Each plan with the position it reaches in one hidden world."""
    if view.phase != Phase.MAIN:
        raise ValueError("Expected a main phase")
    root = determinize(view, Random(0))
    seen = {position(root)}
    found: list[tuple[Plan, Game]] = [((), root)]
    layer: list[tuple[Plan, Game]] = [((), root)]
    for _ in range(depth):
        following = []
        for plan, game in layer:
            for move in game.legal_actions():
                if not _plannable(move):
                    continue
                trial = game.clone(share_rng=True)  # No plannable move is random.
                _apply(trial.state, trial._board, move)  # Known to be legal.
                key = (*position(trial), trial.is_over)
                if key in seen:
                    continue
                seen.add(key)
                line = (*plan, move)
                # A free road that is still owed leaves the turn unfinished.
                if trial.is_over or trial.state.phase == Phase.MAIN:
                    found.append((line, trial))
                    if len(found) >= limit:
                        return found
                if not trial.is_over:
                    following.append((line, trial))
        layer = following
    return found


def play(game: Game, plan: Plan) -> None:
    """Carry out a plan and pass. A bought point can end the game early.

    A plan can also win only in worlds where the bought card is a point. Elsewhere it may still owe a free road,
    so the turn stays open for whoever plays on.
    """
    for move in plan:
        if game.is_over:
            return
        game.step(move)
    if not game.is_over and game.state.phase == Phase.MAIN:
        game.step(A.END_TURN)


def reached(sim: Game) -> tuple:
    s = sim.state
    return (*map(tuple, s.resources), *map(tuple, s.dev_cards), tuple(s.owners), tuple(s.buildings),
            tuple(s.roads), tuple(s.dev_deck), s.robber, s.phase, tuple(s.knights))


class Usual:
    """The arm that makes one move and leaves the rest of the turn to HeuristicBot, as the planner's own rollouts do."""

    def __init__(self, move: int):
        self.move = move

    def __call__(self, sim: Game) -> None:
        sim.step(self.move)


def _compiled(bot: SearchBot, view, arms: list, worlds: int, rng: Random, end: int) -> np.ndarray:
    """``evaluate`` with the same random draws and leaves, played by the compiled library."""
    p = view.player
    lines = [((arm.move,), False) if isinstance(arm, Usual) else (arm, True) for arm in arms]
    out = np.zeros((worlds, len(arms)))
    where, copies = [], []
    same, winners, leaves = native.sampled(view, lines, worlds, rng, end, merge=True)
    for w in range(worlds):
        for j, (first, winner) in enumerate(zip(same[w], winners[w])):
            if first != j:
                copies.append((w, j, first))
            elif winner == -2:
                where.append((w, j))
            else:
                out[w, j] = winner == p
    if where:
        out[tuple(zip(*where))] = _judge(bot, leaves)
    for w, j, first in copies:
        out[w, j] = out[w, first]
    return out


def evaluate(bot: SearchBot, view, arms: list, worlds: int, rng: Random, end: int) -> np.ndarray:
    """Win value per world (row) and arm (column) on shared hidden cards and dice."""
    if (native.ready(bot) and view.num_players == 4 and len(arms) <= native.MOST_ARMS
            and all(isinstance(arm, Usual) or not callable(arm) for arm in arms)):
        return _compiled(bot, view, arms, worlds, rng, end)
    p = view.player
    out = np.zeros((worlds, len(arms)))
    leaves, where = [], []
    # Every arm replays the same two streams. Restoring a state is far cheaper than copying a generator.
    steals, rolls = Random(0), Random(0)
    world = None
    for w in range(worlds):
        world = determinize(view, rng, like=world)
        steal_state = world.state.rng.getstate()
        rolls.seed(rng.getrandbits(128))
        roll_state = rolls.getstate()
        same = {}
        for j, arm in enumerate(arms):
            sim = world.clone(share_rng=True)
            sim.state.rng = steals
            steals.setstate(steal_state)
            rolls.setstate(roll_state)
            arm(sim) if callable(arm) else play(sim, arm)
            key = reached(sim)
            if key in same:  # Identical turns share one continuation, so they differ by exactly zero.
                same[key].append(j)
                continue
            same[key] = [j]
            bot._advance(sim, p, end, rolls)
            if sim.is_over:
                out[w, j] = sim.winner == p
            else:
                leaves.append(encode(sim.state.public_view(p)).flat())
                where.append((w, j))
        for first, *rest in same.values():
            where += [(w, j, first) for j in rest]
    if leaves:
        values = _judge(bot, np.stack(leaves))
        out[tuple(zip(*[x for x in where if len(x) == 2]))] = values
    for w, j, first in (x for x in where if len(x) == 3):
        out[w, j] = out[w, first]
    return out


def _best(bot: SearchBot, plans: list[Plan], leaves: np.ndarray, keep: int) -> list[Plan]:
    judged = np.arange(len(leaves))
    if bot.ranker and len(leaves) > MOST_JUDGED:
        judged = np.sort(np.argsort(-bot.ranker(leaves), kind="stable")[:MOST_JUDGED])
    order = np.argsort(-_judge(bot, leaves[judged]), kind="stable")[:keep]
    return [plans[i] for i in judged[order]]


def _shortlist(bot: SearchBot, view: PublicView, options: list[tuple[Plan, Game]], keep: int) -> list[Plan]:
    """Rank the reached positions by the network alone."""
    found = [plan for plan, _ in options]
    if len(found) <= keep:
        return found
    return _best(bot, found, np.stack([encode(sim.state.public_view(view.player)).flat() for _, sim in options]), keep)


def _candidates(bot: SearchBot, view: PublicView, choice: int) -> list[Plan]:
    """The shortlist of every turn worth comparing with ``choice``. Passing is no alternative to passing."""
    limit, keep = bot.config.plan_limit, bot.config.plan_keep
    first = int(choice == A.END_TURN)  # The empty plan is listed first.
    listed = native.turns(view, limit, MAX_ACTIONS)
    if listed is None:
        return _shortlist(bot, view, _reach(view, limit)[first:], keep)
    found, leaves = listed[0][first:], listed[1][first:]
    return found if len(found) <= keep else _best(bot, found, leaves, keep)


def improve(bot: SearchBot, view: PublicView, choice: int, rng: Random) -> int:
    """Start a better whole turn, or keep the planner's choice unless a plan clearly leads."""
    plan = better_plan(bot, view, choice, rng)
    return choice if plan is None else (*plan, A.END_TURN)[0]


def better_plan(bot: SearchBot, view: PublicView, choice: int, rng: Random) -> Plan | None:
    """The plan that clearly beats ``choice``, or None."""
    left = _candidates(bot, view, choice)
    best = clear_leader(bot, view, choice, left, rng)
    return None if best is None else left[best]


def clear_leader(bot: SearchBot, view: PublicView, choice: int, arms: list, rng: Random) -> int | None:
    """Index of the arm that clearly beats ``choice``, or None. An arm is a plan or a function that plays on a game.

    Every round compares the remaining arms on shared worlds and keeps the better half, until two are left for the final.
    """
    if not arms:
        return None
    cfg: TurnSearch = bot.config

    usual = Usual(choice)
    end = view.turn + 4 * cfg.rounds
    left = list(range(len(arms)))
    rows = np.empty((0, 1 + len(left)))

    def lead() -> tuple[np.ndarray, np.ndarray]:
        gain = rows[:, 1:] - rows[:, :1]
        return gain.mean(0), gain.std(0, ddof=1) / len(gain) ** .5

    while True:
        final = len(left) <= 2
        worlds = cfg.plan_final if final else cfg.plan_worlds
        rows = np.concatenate((rows, evaluate(bot, view, [usual, *(arms[i] for i in left)], worlds, rng, end)))
        mean, error = lead()
        best = int(mean.argmax())
        if final:
            return left[best] if mean[best] > max(cfg.plan_lead, cfg.plan_errors * error[best]) else None
        if (mean + 2 * error < cfg.plan_lead).all():
            return None  # Nothing is likely to catch the usual choice.
        half = np.argsort(-mean, kind="stable")[:max(2, len(left) // 2)]
        left = [left[i] for i in half]
        rows = rows[:, [0, *(1 + half)]]
