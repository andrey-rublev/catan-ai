"""Paired counterfactuals from the acting seat's information set."""
from dataclasses import replace
from random import Random

import numpy as np

from catan.engine import Game, PublicView, actions as A
from . import native
from .encode import encode
from .rollout import predict
from .search import SearchBot, determinize


def terms(offer: int) -> tuple[int, int, int, int]:
    _, give, take = A.decode(offer)
    return *A.bundle(give), *A.bundle(take)


def deal(view: PublicView, rng: Random) -> Game:
    """Reserve publicly pledged cards before allocating the unknown pool."""
    assert view.pending_offer is not None
    g, n, t, m = terms(view.pending_offer)
    known = [(view.turn_player, g, n)] + [(q, t, m) for q in view.accepted]
    bank, counts = list(view.bank), list(view.resource_counts)
    for q, r, k in known:
        if q != view.player:
            bank[r] += k
            counts[q] -= k
    world = determinize(replace(view, bank=tuple(bank), resource_counts=tuple(counts)), rng)
    s = world.state
    for q, r, k in known:
        if q != view.player:
            s.bank[r] -= k
            s.resources[q][r] += k
    s.current_player = view.turn_player
    return world


def exchange(world: Game, partner: int, offer: int) -> None:
    g, n, t, m = terms(offer)
    hands = world.state.resources
    owner = hands[world.state.turn_player]
    owner[g] -= n
    owner[t] += m
    hands[partner][g] += n
    hands[partner][t] -= m


def paired(bot: SearchBot, view: PublicView, samples: int = 6) -> dict[int, tuple[float, float]]:
    """Return actor and counterpart win deltas relative to no exchange.

    Advance to the actor's next main phase. No more trades in the simulation.
    """
    assert view.pending_offer is not None
    p = view.player
    own = p == view.turn_player
    partners = view.accepted if own else (view.turn_player,)
    rng = Random(bot.config.seed + 100 * view.turn + p)
    leaves, indices = [], []
    totals = np.zeros((1 + len(partners), 1 + len(partners)))
    compiled = native.ready(bot)
    for _ in range(samples):
        world = deal(view, rng)
        dice = rng.getrandbits(128)
        for j, q in enumerate((None, *partners)):
            sim = world.clone()
            if q is not None:
                exchange(sim, q if own else p, view.pending_offer)
            if compiled:
                _, (winner,), rows = native.rollouts(sim, [((), False)], sim.state.rng.getstate(),
                                                     Random(dice).getstate(), p, view.turn + 1, seats=(p, *partners))
                if winner == -2:
                    leaves.extend(rows)
                    indices.extend((j, k) for k in range(1 + len(partners)))
                else:
                    totals[j] += [winner == seat for seat in (p, *partners)]
                continue
            bot._advance(sim, p, view.turn + 1, Random(dice))
            for k, seat in enumerate((p, *partners)):
                if sim.is_over:
                    totals[j, k] += sim.winner == seat
                else:
                    indices.append((j, k))
                    leaves.append(encode(sim.state.public_view(seat)).flat())
    if leaves:
        mask = np.ones((len(leaves), A.ACTION_SPACE_SIZE), bool)
        _, values = predict(bot.weights, np.stack(leaves), mask)
        np.add.at(totals, tuple(zip(*indices)), values)
    delta = (totals - totals[0]) / samples
    return {q: (float(delta[j, 0]), float(delta[j, j]))
            for j, q in enumerate(partners, 1)}
