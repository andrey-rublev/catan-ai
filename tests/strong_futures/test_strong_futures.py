"""Tests for the paired comparison and the information available to each seat."""
from pathlib import Path
from random import Random

import numpy as np
import pytest

from catan.engine import DevCard, Game, Phase, PublicView, actions as A
from catan.rl import action_cards, native, strong_futures as future, turn_plans as turns
from catan.rl.encode import encode
from catan.rl.portable import PortableBot
from catan.rl.search import SearchBot, determinize

SEED = 2_840_000_400_000
HARD = Path("checkpoints/v11a-offers/hard.npz")
pytestmark = pytest.mark.skipif(native._LIB is None or not HARD.exists(), reason="needs native Hard")


@pytest.fixture
def bot() -> SearchBot:
    return PortableBot(HARD).planner


def situation() -> Game:
    game = Game.new(4, seed=SEED)
    while game.state.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
        game.step(game.legal_actions()[0])
    s = game.state
    s.turn, s.dice_roll, s.phase = 17, 6, Phase.MAIN
    s.resources = [[4, 4, 2, 3, 3], [1, 1, 0, 1, 0], [0, 2, 0, 0, 1], [1, 0, 1, 1, 0]]
    s.bank = [19 - sum(column) for column in zip(*s.resources)]
    for p, card in enumerate([DevCard.ROAD_BUILDING, DevCard.KNIGHT, DevCard.VICTORY_POINT]):
        s.dev_cards[p][card] += 1
        s.dev_deck.remove(card)
    return Game(s)


def swap(game: Game, a: int, b: int) -> Game:
    other = game.clone()
    for hands in (other.state.resources, other.state.dev_cards):
        hands[a], hands[b] = hands[b], hands[a]
    other.state.dev_deck.reverse()
    other.state.rng.seed(SEED + 1)
    return other


def test_hidden_deal_never_reaches_search(bot: SearchBot) -> None:
    game = situation()
    other = swap(game, 1, 2)
    assert game.state.resources != other.state.resources
    assert game.state.dev_cards != other.state.dev_cards
    assert game.state.public_view(0) == other.state.public_view(0)
    arms = [turns.Usual(A.END_TURN), (A.BUY_DEV,), ()]
    outputs = []
    for real in (game, other):
        view = real.state.public_view(0)
        before = real.state.rng.getstate()
        outputs.append(future.evaluate(bot, view, arms, 5, Random(SEED + 2)))
        assert real.state.rng.getstate() == before
        assert real.state.public_view(0) == view
    np.testing.assert_array_equal(*outputs)
    np.testing.assert_allclose(outputs[0][:, 0], outputs[0][:, 2], atol=1e-6)


def test_rival_uses_only_its_observation(bot: SearchBot, monkeypatch: pytest.MonkeyPatch) -> None:
    sim = situation()
    sim.step(A.END_TURN)
    sim.state.phase, sim.state.dice_roll = Phase.MAIN, 6
    sim.state.dev_cards[0], sim.state.dev_cards[3] = sim.state.dev_cards[3], sim.state.dev_cards[0]
    other = swap(sim, 2, 3)
    assert sim.state.resources != other.state.resources
    assert sim.state.dev_cards != other.state.dev_cards
    a, b = (g.state.public_view(1) for g in (sim, other))
    assert a == b
    calls = []
    original_turns = native.turns

    def listing(view: PublicView, limit: int, depth: int):
        assert isinstance(view, PublicView) and view.player == 1
        calls.append(view)
        return original_turns(view, limit, depth)

    monkeypatch.setattr(native, "turns", listing)
    assert future.replies(bot, [a, b]) == [future.replies(bot, [b])[0]] * 2
    assert calls == [a, b]


def test_matches_independent_engine_replay(bot: SearchBot) -> None:
    view = situation().state.public_view(0)
    assert len(native.turns(view, 400, 4)[0]) > turns.MOST_JUDGED
    assert future.replies(bot, [view])[0] == action_cards.finish(bot, view)
    arms = [turns.Usual(A.BUY_DEV), (A.BUY_DEV,), ()]
    rng = Random(SEED + 4)
    scores = future.evaluate(bot, view, arms, 6, rng)
    replay = Random(SEED + 4)
    for row in scores:
        world = determinize(view, replay)
        seed = replay.getrandbits(128)
        for arm, score in zip(arms, row):
            sim, dice = world.clone(), Random(seed)
            if isinstance(arm, turns.Usual):
                sim.step(arm.move)
            else:
                turns.play(sim, arm)
            for q in (1, 2, 3):
                bot._advance(sim, q, view.turn + q, dice)
                rival = sim.state.public_view(q)
                assert rival.player == sim.current_player
                turns.play(sim, action_cards.finish(bot, rival))
            bot._advance(sim, 0, view.turn + 4, dice)
            expected = bot.leaves(encode(sim.state.public_view(0)).flat()[None])[0]
            assert score == pytest.approx(expected, abs=2e-6)
    assert rng.getstate() == replay.getstate()


def test_final_only_and_terminal_draw(bot: SearchBot) -> None:
    game = situation()
    game.state.max_turns = game.state.turn + 1
    view = game.state.public_view(0)
    rng = Random(SEED + 5)
    with pytest.raises(ValueError):
        future.evaluate(bot, view, [()] * 4, 2, rng)
    scores = future.evaluate(bot, view, [turns.Usual(A.END_TURN), ()], 2, rng)
    assert not scores.any()
    assert future.select(bot, scores) == 0
