from dataclasses import replace
from random import Random

import pytest

from catan.bots import HeuristicBot, STYLES
from catan.engine import (Action, ActionType as K, Game, MAX_OFFERS, Phase,
                          TRADE_ACTION_SPACE_SIZE, actions as A, decode, encode)


def position() -> Game:
    s = Game.new(seed=7, player_trades=True).state
    s.phase, s.turn, s.dice_roll = Phase.MAIN, 12, 6
    s.resources = [[2, 0, 0, 0, 0], [0, 2, 0, 0, 0], [0, 0, 1, 0, 0], [0, 1, 0, 0, 0]]
    s.bank = [19 - sum(row) for row in zip(*s.resources)]
    return Game(s)


def test_public_negotiation_and_atomic_exchange() -> None:
    g = position()
    s = g.state
    for i in range(A.OFFER, TRADE_ACTION_SPACE_SIZE):
        assert encode(decode(i)) == i
    with pytest.raises(ValueError):
        encode(Action(K.OFFER, 0, 5))
    with pytest.raises(ValueError):
        g.step(encode(Action(K.OFFER, 1, 0)))
    assert g.legal_mask().shape == (TRADE_ACTION_SPACE_SIZE,)
    assert set(g.legal_mask().nonzero()[0]) == set(g.legal_actions())
    before = s.public_view(2)
    offer = encode(Action(K.OFFER, 5, 1))
    g.step(offer)
    assert s.public_view(2).pending_offer == offer
    assert s.current_player == 1 and s.turn_player == 0
    for i in (A.END_TURN, A.CANCEL, offer, A.CONFIRM + 1):
        with pytest.raises(ValueError):
            g.step(i)
    g.step(A.ACCEPT)
    assert g.legal_actions() == [A.DECLINE]
    with pytest.raises(ValueError):
        g.step(A.ACCEPT)
    g.step(A.DECLINE)
    g.step(A.ACCEPT)
    v = s.public_view(2)
    assert v.accepted == (1, 3) and v.resource_counts == before.resource_counts
    with pytest.raises(ValueError):
        g.step(A.CONFIRM + 2)
    copy = g.clone()
    copy.step(A.CANCEL)
    assert copy.state.resources == s.resources and copy.state.pending_offer is None
    g.step(A.CONFIRM + 3)
    after = s.public_view(2)
    assert s.resources == [[0, 1, 0, 0, 0], [0, 2, 0, 0, 0], [0, 0, 1, 0, 0], [2, 0, 0, 0, 0]]
    assert after.last_trade == (12, 0, 3, offer)
    assert after.resource_counts == (1, 2, 1, 2) and after.bank == before.bank
    assert after.resources == before.resources and not after.accepted
    assert s.pending_offer is None and s.current_player == s.turn_player == 0
    assert copy.state.resources[0][0] == 2


def test_turn_limit_and_hidden_information() -> None:
    g = position()
    s = g.state
    alt = g.clone()
    alt.state.resources[2], alt.state.resources[3] = alt.state.resources[3], alt.state.resources[2]
    assert alt.legal_actions() == g.legal_actions()
    assert s.public_view(0) == alt.state.public_view(0)
    offer = encode(Action(K.OFFER, 0, 6))
    for _ in range(MAX_OFFERS):
        g.step(offer)
        assert A.ACCEPT in g.legal_actions()
        g.step(A.DECLINE)
        g.step(A.DECLINE)
        assert g.legal_actions() == [A.DECLINE]
        g.step(A.DECLINE)
        assert s.pending_offer is None
    with pytest.raises(ValueError):
        g.step(offer)
    g.step(A.END_TURN)
    assert not s.offers and s.phase == Phase.PRE_ROLL
    with pytest.raises(ValueError):
        g.step(encode(Action(K.OFFER, 1, 0)))
    g.step(A.ROLL)
    while s.phase != Phase.MAIN:
        g.step(g.legal_actions()[0])
    assert encode(Action(K.OFFER, 1, 0)) in g.legal_actions()


@pytest.mark.parametrize("policy", [HeuristicBot, *STYLES.values()])
def test_bots_trade_for_progress_only(policy: type[HeuristicBot]) -> None:
    g = position()
    bot = policy()
    assert policy(trades=False).act(g, g.legal_actions()) == A.END_TURN
    offer = bot.act(g, g.legal_actions())
    assert decode(offer) == Action(K.OFFER, 0, 1)
    g.step(offer)
    view = g.state.public_view(1)
    moves = g.legal_actions()
    assert bot.choose(view, moves) == A.ACCEPT
    assert bot.choose(replace(view, visible_vp=(4, 3, 3, 2)), moves) == A.DECLINE
    assert bot.choose(replace(view, resources=(1, 1, 0, 0, 0)), moves) == A.DECLINE
    assert policy(trades=False).act(g, moves) == A.DECLINE
    g.step(A.ACCEPT)
    g.step(A.DECLINE)
    g.step(A.DECLINE)
    g.step(bot.act(g, g.legal_actions()))
    assert g.state.last_trade is not None


def test_random_games_with_trades_terminate() -> None:
    rng = Random(870)
    traded = 0
    for seed in range(2000):
        g = Game.new(2 + seed % 3, seed=seed, player_trades=True)
        g.random_playout(rng)
        s = g.state
        assert g.is_over and s.turn <= s.max_turns and s.pending_offer is None
        assert all(min(row) >= 0 for row in s.resources)
        assert all(sum(row) == 19 for row in zip(s.bank, *s.resources))
        traded += s.last_trade is not None
    assert traded > 0
