"""Task 71. Capture the runner-up from the acting seat's information only."""
from dataclasses import dataclass, replace
from functools import partial
import gc
from random import Random

from tools.buy_or_wait import branches, finish, step
from tools.next69 import ROOT, hard
from catan.engine import Game, Phase, PublicView, actions as A
from catan.rl import native
from catan.rl.adaptive import race
from catan.rl.draft import opening_scores
from catan.rl.encode import TO_ENGINE, encode
from catan.rl.endgame import tactic
from catan.rl.forecast import _evaluate, _widen
from catan.rl.rollout import predict
from catan.rl.search import SearchBot
from catan.rl.trading import TradeBot
from catan.rl.turn_plans import MAX_ACTIONS, _best, _reach, clear_leader

import numpy as np

HARD = ROOT / "checkpoints/v12a-taught/hard.npz"
player = partial(hard, HARD)


@dataclass(frozen=True)
class Decision:
    view: PublicView
    usual: int
    other: int


class OfferScores:
    """Listen to the actual adaptive search before it rejects nonpositive gains."""

    def __init__(self, trader: TradeBot):
        self.options: list[tuple[int, float, float]] = []
        search = trader.negotiator
        original = search._option

        def scored(view: PublicView, offer: int, worlds: int) -> tuple[int, float, float]:
            result = original(view, offer, worlds)
            self.options.append(result)
            return result

        search._option = scored


def prior(bot: SearchBot, view: PublicView, moves: list[int]) -> dict[int, float]:
    order = TO_ENGINE[view.player]
    mask = np.zeros(len(order), dtype=bool)
    mask[moves] = True
    weights = bot.main_policy if view.phase == Phase.MAIN else bot.weights
    logits, _ = predict(weights, encode(view).flat()[None], mask[order][None])
    prob = np.exp((logits[0] - logits.max()) / bot.joint.temperature)
    return dict(zip(order, (prob / prob.sum()).tolist()))


def search_rng(bot: SearchBot, view: PublicView) -> Random:
    return Random(bot.config.seed + 100 * view.turn + view.setup_index * 4 + view.player)


def opening(bot: SearchBot, view: PublicView, moves: list[int], usual: int) -> int:
    """Reconstruct forecast.opening_options' final ranking, without changing its shortlist."""
    rng = search_rng(bot, view)
    scores = opening_scores(view, moves, prior(bot, view, moves))
    sites = _widen(view, moves, np.argsort(-scores, kind="stable")[:7])
    rng.seed(f"{rng.getrandbits(128)}:{view.board.numbers}:{view.board.resources}")
    initial = rng.getstate()
    blend = view.setup_index < 3
    repeats = bot.config.first_forecasts if blend else bot.config.later_forecasts

    def evaluate(realistic: bool) -> np.ndarray:
        return np.mean([_evaluate(bot, view, moves, rng, scores, sites, realistic=realistic)
                        for _ in range(repeats)], axis=0)

    values = evaluate(False)
    if blend:
        finalists = np.argsort(-values, kind="stable")[:bot.joint.finalists]
        sites = sites[finalists]
        rng.setstate(initial)
        values = (values[finalists] + evaluate(True)) / 2
    ranked = sites[np.argsort(-values, kind="stable")]
    if moves[ranked[0]] != usual:
        raise RuntimeError("Opening ranking diverged from Hard")
    return moves[ranked[1]]


def restricted_main(bot: SearchBot, view: PublicView, allowed: list[int]) -> int:
    """SearchBot._usual on a restricted first action, including the whole-turn stage.

    Hard's ordinary improve() regenerates every legal first action from the
    snapshot. Filter the plan list too, or the excluded move can win again.
    """
    if len(allowed) == 1:
        return allowed[0]
    forced = tactic(view, allowed, defense_vp=bot.joint.defense_vp)
    if forced is not None:
        return forced
    cfg = bot.config
    rng = search_rng(bot, view)
    prob = prior(bot, view, allowed)
    candidates = sorted(allowed, key=prob.__getitem__, reverse=True)[:cfg.top_k]
    # The heuristic requires pass as its fallback. If it abstains when
    # pass is excluded, no candidate receives the baseline bonus.
    baseline = bot.fast.choose(view, allowed if A.END_TURN in allowed else [A.END_TURN, *allowed])
    if baseline in allowed and baseline not in candidates:
        candidates.append(baseline)
    bias = np.array([cfg.prior * (prob[i] + .5 * (i == baseline)) for i in candidates])
    choice = race(bot, view, candidates, bias, rng)
    listed = native.turns(view, cfg.plan_limit, MAX_ACTIONS)
    if listed is None:
        options = _reach(view, cfg.plan_limit)
        plans = [line for line, _ in options]
        leaves = np.stack([encode(g.state.public_view(view.player)).flat() for _, g in options])
    else:
        plans, leaves = listed
    keep = [i for i, plan in enumerate(plans)
            if (plan[0] in allowed if plan else A.END_TURN in allowed and choice != A.END_TURN)]
    arms = [plans[i] for i in keep]
    if len(arms) > cfg.plan_keep:
        arms = _best(bot, arms, leaves[keep], cfg.plan_keep)
    best = clear_leader(bot, view, choice, arms, rng)
    return choice if best is None else (*arms[best], A.END_TURN)[0]


def build(move: int) -> bool:
    return move == A.END_TURN or A.ROAD <= move < A.DISCARD


def candidates(view: PublicView, moves: list[int], usual: int,
               scores: list[tuple[int, float, float]], bot: SearchBot) -> dict[str, list[int]]:
    """Legal sets for each question. A road can pose two distinct questions."""
    if len(moves) < 2:
        return {}
    others = [m for m in moves if m != usual]
    if view.phase == Phase.SETUP_SETTLEMENT:
        return {"first" if view.setup_index < 4 else "second": others}
    if view.phase == Phase.ROBBER:
        return {"robber": others}
    if view.phase == Phase.DISCARD:
        return {"discard": others}
    if view.phase == Phase.PRE_ROLL:
        if A.KNIGHT in moves and usual in (A.ROLL, A.KNIGHT):
            return {"knight": [A.ROLL if usual == A.KNIGHT else A.KNIGHT]}
        return {}
    if view.pending_offer is not None:
        return {"answer": others} if A.ACCEPT in moves else {}
    result = {}
    if A.ROAD <= usual < A.SETTLEMENT:
        result["road"] = [m for m in others if A.ROAD <= m < A.SETTLEMENT]
    if view.phase == Phase.MAIN and build(usual):
        result["build"] = [m for m in others if build(m) and A.decode(m).kind != A.decode(usual).kind]
    if scores and usual != A.BUY_DEV:
        proposal = max(scores, key=lambda x: x[1])[0]
        if usual >= A.OFFER:
            if usual != proposal:
                raise RuntimeError("Proposal ranking diverged from Hard")
            legacy = [m for m in moves if m < A.ACTION_SPACE_SIZE]
            ordinary = legacy[0] if len(legacy) == 1 else bot._usual(view, legacy)
            if ordinary != A.BUY_DEV:
                result["offer"] = [ordinary]
        else:
            result["offer"] = [proposal]
    return {k: v for k, v in result.items() if v}


def alternative(kind: str, view: PublicView, moves: list[int], usual: int,
                allowed: list[int], bot: SearchBot) -> Decision:
    if len(allowed) == 1:
        other = allowed[0]
    elif view.phase == Phase.SETUP_SETTLEMENT:
        other = opening(bot.opener, view, moves, usual)
    elif view.phase == Phase.MAIN:
        other = restricted_main(bot, view, allowed)
    else:
        chooser = bot.opener if view.phase == Phase.SETUP_ROAD else bot
        other = chooser._usual(view, allowed)
    if other not in allowed or other not in moves or other == usual or A.BUY_DEV in (usual, other):
        raise RuntimeError(f"Invalid {kind} comparison")
    return Decision(view, usual, int(other))


def redeal(view: PublicView, seed: int) -> tuple[Game, Game]:
    if view.pending_offer is None:
        return branches(view, seed)
    # Task 70's sampler drops negotiation fields. Condition its uniform
    # resource allocation on the publicly demonstrated ability to pay.
    game, _ = branches(replace(view, pending_offer=None, accepted=()), seed)
    s = game.state
    s.pending_offer, s.accepted = view.pending_offer, view.accepted
    _, give, want = A.decode(view.pending_offer)
    requirements = [(view.turn_player, *A.bundle(give))]
    requirements.extend((q, *A.bundle(want)) for q in view.accepted)
    rng = Random(seed + 2)
    others = [q for q in range(4) if q != view.player]
    cards = [r for q in others for r, n in enumerate(s.resources[q]) for _ in range(n)]
    while any(s.resources[q][r] < n for q, r, n in requirements):
        rng.shuffle(cards)
        start = 0
        for q in others:
            end = start + view.resource_counts[q]
            hand = cards[start:end]
            s.resources[q] = [hand.count(r) for r in range(5)]
            start = end
    if s.public_view(view.player) != view:
        raise RuntimeError("Reply observation changed")
    return game, game.clone()


def pair(d: Decision, seed: int, deadline: float) -> tuple[int | None, int | None]:
    def play(game: Game, move: int) -> int | None:
        if move == A.ROLL:
            # Leave the initial roll to finish's dice stream, just as after a
            # knight. Restrict the cached legal list for exactly one step.
            if move not in game.legal_actions():
                raise ValueError("Expected a legal roll")
            game._moves = [A.ROLL]
        else:
            step(game, move, Random(seed + 1))
        return finish(game, seed + 1, deadline, player)

    first, second = redeal(d.view, seed)
    results = play(first, d.usual), play(second, d.other)
    # Each fresh planner and negotiator reference each other and hold
    # large native inference arrays. Bound peak memory across 26 workers.
    gc.collect()
    return results
