"""The compiled value network, and the wider offer search it makes affordable."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from catan.bots import HeuristicBot
from catan.engine import Game, Phase, actions as A
from catan.rl import native, release_gate
from catan.rl.league import Player
from catan.rl.offer_mixed import WideOfferSearch
from catan.rl.portable import PortableBot
from catan.rl.rollout import Leaves, predict_values
from catan.rl.trading import TradeBot, room_moves

HARD = Path("checkpoints/v11a-offers/hard.npz")
SEED = 2_870_000_900_000
pytestmark = pytest.mark.skipif(native._LIB is None or not HARD.exists(), reason="needs the compiled library and Hard")


@pytest.fixture(scope="module")
def model():
    return PortableBot(HARD).model


@pytest.fixture(scope="module")
def some():
    """Decisions in which the player to move could make an offer."""
    found, medium, seed = [], HeuristicBot(), SEED
    while len(found) < 12:
        game = Game.new(4, seed=seed, player_trades=True)
        seed += 1
        while not game.is_over and len(found) < 12:
            moves, s = room_moves(game), game.state
            if s.turn >= 8 and s.phase == Phase.MAIN and s.pending_offer is None and moves[-1] >= A.OFFER:
                found.append((game.clone(), moves))
            game.step(medium.act(game, moves))
    return found


def build(model) -> TradeBot:
    return TradeBot(model.weights, model.search, values=model.values, trade_search="offers3")


def test_compiled_network_gives_the_same_values(model, some):
    if not native.Net.fits(model.values):
        pytest.skip("needs AVX2")
    net = native.Net(model.values)
    lists = [native.turns(g.state.public_view(g.current_player), 200, 4)[1] for g, _ in some]
    for x in lists:
        for n in (0, 1, 5, 6, 7, len(x)):  # It works on six rows at a time.
            if n:
                np.testing.assert_allclose(net(x[:n]), predict_values(model.values, x[:n]), atol=1e-5)
    assert len(net(lists[0][:0])) == 0
    mixed = np.concatenate([x[:3] for x in lists])  # Different islands and players in one call.
    np.testing.assert_allclose(net(mixed), predict_values(model.values, mixed), atol=1e-5)
    with ThreadPoolExecutor(4) as pool:  # The app thinks in several threads.
        for x, out in zip(lists * 5, pool.map(net, lists * 5)):
            np.testing.assert_array_equal(out, net(x))


def test_without_avx2_the_slower_way_is_used(model, some, monkeypatch):
    monkeypatch.setattr(native.Net, "fits", staticmethod(lambda w: False))
    leaves = Leaves(model.values)
    assert leaves.net is None
    x = native.turns(some[0][0].state.public_view(some[0][0].current_player), 60, 4)[1]
    np.testing.assert_allclose(leaves(x), predict_values(model.values, x), atol=1e-5)


def test_offers_are_legal_and_ignore_hidden_hands(model, some):
    offered = 0
    for game, moves in some:
        move = build(model).act(game, moves)
        assert move in moves
        offered += move >= A.OFFER
        other, p = game.clone(), game.current_player
        hands = other.state.resources
        for a in range(4):
            for b in range(a):
                if p not in (a, b) and sum(hands[a]) == sum(hands[b]):
                    hands[a], hands[b] = hands[b], hands[a]
        other.state.dev_deck.reverse()
        assert build(model).act(other, moves) == move
    assert offered


def test_the_release_gate_gives_every_seat_its_own_bot(model):
    table = release_gate._Seats(Player(HARD, model.search))
    alone = [release_gate._CachedTrader(Player(HARD, model.search)) for _ in range(4)]
    game = Game.new(4, seed=SEED, player_trades=True)
    while not game.is_over and game.state.turn < 24:
        moves = room_moves(game)
        move = moves[0] if len(moves) == 1 else table.act(game, moves)
        assert len(moves) == 1 or move == alone[game.current_player].act(game, moves)
        game.step(move)
    beliefs = [bot.negotiator.replies.beliefs.hard for bot in table.bots]
    assert any(beliefs) and beliefs == [bot.negotiator.replies.beliefs.hard for bot in alone]


def test_the_release_gate_can_load_it(tmp_path):
    pytest.importorskip("torch")
    source = HARD.with_name("best.pt")
    if not source.exists():
        pytest.skip("needs the training checkpoint")
    player = release_gate._prepare(source, tmp_path / "candidate.pt", offers3=True)
    assert type(release_gate._CachedTrader(player).negotiator) is WideOfferSearch
    with pytest.raises(ValueError):
        release_gate._prepare(source, tmp_path / "both.pt", offers2=True)
