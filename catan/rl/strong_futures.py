"""Paired final-round probe for v11a-offers. Only simulated rivals change."""
from collections.abc import Sequence
from random import Random

import numpy as np

from catan.engine import PublicView, actions as A
from . import fast_rollout, native, turn_plans as turns
from .endgame import winning_line
from .search import SearchBot, determinize
from .turn_plans import Plan, Usual

STREAM = 2_840_000_500_000


def replies(bot: SearchBot, views: Sequence[PublicView]) -> list[Plan]:
    """Batch action_cards.finish over distinct acting-seat observations."""
    result: dict[PublicView, Plan] = {}
    unique = list(dict.fromkeys(views))
    # Bound the lifetime of native.turns' backing buffers on rich hands.
    for start in range(0, len(unique), 32):
        pending = []
        for view in unique[start:start + 32]:
            if view.my_vp >= 7:
                legal = determinize(view, Random(STREAM)).legal_actions()
                if line := winning_line(view, legal):
                    result[view] = line
                    continue
            listed = native.turns(view, bot.config.plan_limit, turns.MAX_ACTIONS)
            if listed is None:
                options = turns._reach(view, bot.config.plan_limit)
                result[view] = turns._shortlist(bot, view, options, 1)[0]
                continue
            plans, leaves = listed
            if len(plans) == 1:
                result[view] = plans[0]
            else:
                pending.append((view, plans, leaves))
        if not pending:
            continue
        large = [x for _, _, x in pending if len(x) > turns.MOST_JUDGED]
        ranks = bot.ranker(np.concatenate(large)) if large else None
        chosen, inputs = [], []
        offset = 0
        for view, plans, leaves in pending:
            if len(leaves) > turns.MOST_JUDGED:
                scores = ranks[offset:offset + len(leaves)]
                offset += len(leaves)
                keep = np.sort(np.argsort(-scores, kind="stable")[:turns.MOST_JUDGED])
                leaves = leaves[keep]
                plans = [plans[i] for i in keep]
            chosen.append((view, plans))
            inputs.append(leaves)
        values = turns._judge(bot, np.concatenate(inputs))
        offset = 0
        for view, plans in chosen:
            result[view] = plans[int(values[offset:offset + len(plans)].argmax())]
            offset += len(plans)
    return [result[v] for v in views]


def evaluate(bot: SearchBot, view: PublicView, arms: Sequence[Usual | Plan],
             count: int, rng: Random) -> np.ndarray:
    """Replay Hard's final deals. Keep its incumbent continuation and all pre-roll play."""
    if len(arms) > 3 or bot.config.rounds != 1 or view.num_players != 4:
        raise ValueError("Expected at most three finalists and one four-seat round")
    p = view.player
    active = []
    world = None
    for w in range(count):
        world = determinize(view, rng, like=world)
        seed = rng.getrandbits(128)
        for j, arm in enumerate(arms):
            sim = world.clone()
            arm(sim) if isinstance(arm, Usual) else turns.play(sim, arm)
            active.append((w, j, sim, Random(seed)))

    out = np.zeros((count, len(arms)))
    features, where = [], []
    for step in (1, 2, 3):
        live, views = [], []
        for w, j, sim, dice in active:
            q = (p + step) % 4
            fast_rollout.advance(sim, bot.fast, q, view.turn + step, dice)
            if sim.is_over:
                out[w, j] = sim.winner == p
            else:
                live.append((w, j, sim, dice))
                views.append(sim.state.public_view(q))
        active = live
        for (w, j, sim, dice), line in zip(live, replies(bot, views), strict=True):
            if step < 3:
                turns.play(sim, line)
                continue
            # Let the existing library run the last reply, our roll and the leaf encoder.
            _, (winner,), rows = native.rollouts(sim, [(line, True)], sim.state.rng.getstate(),
                                                dice.getstate(), p, view.turn + 4)
            if winner == -2:
                features.append(rows)
                where.append((w, j))
            else:
                out[w, j] = winner == p
    if where:
        out[tuple(zip(*where))] = turns._judge(bot, np.concatenate(features))
    return out


def select(bot: SearchBot, scores: np.ndarray) -> int:
    """Hard's paired lead test. Column zero continues its single-action choice."""
    gains = scores[:, 1:] - scores[:, :1]
    means = gains.mean(0)
    j = int(means.argmax())
    error = gains.std(0, ddof=1)[j] / len(scores) ** .5
    return j + 1 if means[j] > max(bot.config.plan_lead, bot.config.plan_errors * error) else 0


def first(arm: Usual | Plan) -> int:
    return arm.move if isinstance(arm, Usual) else (arm or (A.END_TURN,))[0]
