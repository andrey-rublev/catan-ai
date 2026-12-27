"""Check information boundaries both before a card and after its result."""
from pathlib import Path
from random import Random

import numpy as np
import pytest

from catan.engine import DevCard, Game, Phase, actions as A
from catan.rl import action_cards as cards, native
from catan.rl.portable import PortableBot
from catan.rl.search import determinize
from catan.rl.trading import TradeBot, room_moves

SEED = 2_830_000_400_000
HARD = Path("checkpoints/v11a-offers/hard.npz")
pytestmark = pytest.mark.skipif(native._LIB is None or not HARD.exists(), reason="needs installed native Hard")


def position() -> Game:
    game = Game.new(seed=SEED, player_trades=True)
    while game.state.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
        game.step(game.legal_actions()[0])
    s = game.state
    s.turn, s.dice_roll, s.phase = 17, 6, Phase.MAIN
    s.resources = [[1, 0, 1, 1, 0], [0, 2, 0, 0, 0], [0, 0, 1, 0, 1], [1, 0, 0, 0, 1]]
    s.bank = [19 - sum(column) for column in zip(*s.resources)]
    for card in (DevCard.KNIGHT, DevCard.MONOPOLY):
        s.dev_deck.remove(card)
        s.dev_cards[0][card] += 1
    return Game(s)


def candidate() -> TradeBot:
    trader = PortableBot(HARD).trader
    cards.enable(trader)
    return trader


def test_hidden_swap_root_and_continuation() -> None:
    a = position()
    b = a.clone()
    b.state.resources[2], b.state.resources[3] = b.state.resources[3], b.state.resources[2]
    b.state.dev_deck.reverse()
    b.state.rng.seed(SEED + 1)
    view = a.state.public_view(0)
    assert view == b.state.public_view(0)
    assert room_moves(a) == room_moves(b)
    x, y = candidate(), candidate()
    moves = [m for m in room_moves(a) if m < A.ACTION_SPACE_SIZE]
    assert x.planner.act(a, moves) == y.planner.act(b, moves)
    assert x.planner.pending == y.planner.pending
    assert x.act(a, room_moves(a)) == y.act(b, room_moves(b))
    rob = a.clone()
    rob.step(A.KNIGHT)
    theft = next(m for m in rob.legal_actions() if A.decode(m).b == 1)
    for prefix in [(A.KNIGHT, theft), (A.MONOPOLY + 4,)]:
        line = cards.contingent(x.planner.bot, a, prefix, {})
        assert line == cards.contingent(y.planner.bot, b, prefix, {})
        for game in (a.clone(), b.clone()):
            for action in line:
                assert action in game.legal_actions()
                game.step(action)
    assert a.state.public_view(0) == view


def test_observation_and_native_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    game = position()
    view = game.state.public_view(0)
    bot = candidate().planner.bot
    lines = cards.prefixes(view, room_moves(game))
    assert len([line for line in lines if line[0] == A.KNIGHT]) == 3
    assert {i for i, *rest in lines if not rest} == {A.MONOPOLY + r for r in (0, 1, 2, 4)}
    seen = set()
    original = cards.finish

    def observe(bot, after):
        assert after.dev_played and after.phase == Phase.MAIN
        seen.add(after.resources)
        return original(bot, after)

    monkeypatch.setattr(cards, "finish", observe)
    arms = [((A.END_TURN,), False)] + [(line, True) for line in lines]
    rng = Random(SEED + 2)
    scores = cards.evaluate(bot, view, arms, 3, rng, {})
    assert scores.shape == (3, len(arms)) and np.isfinite(scores).all()
    assert len(seen) >= 4
    rng = Random(SEED + 2)
    for row in scores:
        world = determinize(view, rng)
        dice = Random(rng.getrandbits(128)).getstate()
        for score, (prefix, close) in zip(row, arms):
            sim = world.clone()
            for move in prefix:
                sim.step(move)
            suffix = original(bot, sim.state.public_view(0)) if close else ()
            _, results, leaves = native.rollouts(sim, [(suffix, close)], sim.state.rng.getstate(),
                                                 dice, 0, view.turn + 4)
            value = bot.leaves(leaves)[0] if results[0] == -2 else float(results[0] == 0)
            assert score == pytest.approx(value, abs=1e-5)


def test_knight_target_and_unrelated_robber(monkeypatch: pytest.MonkeyPatch) -> None:
    game = position()
    bot = candidate().planner
    game.state.offers = (A.OFFER,)
    moves = [m for m in game.legal_actions() if m < A.ACTION_SPACE_SIZE]
    choices = cards.prefixes(game.state.public_view(0), moves)
    target = choices[-1]
    monkeypatch.setattr(cards, "choose", lambda *args: target)
    assert bot.act(game, moves) == A.KNIGHT
    game.step(A.KNIGHT)
    assert bot.act(game, game.legal_actions()) == target[1]
    game.state.turn += 4
    assert bot.act(game, game.legal_actions()) == bot.bot.act(game, game.legal_actions())
    assert bot.pending is None


def test_immediate_army_takes_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    game = position()
    s = game.state
    for _ in range(2):
        s.dev_deck.remove(DevCard.KNIGHT)
        s.knights[0] += 1
    for v, owner in enumerate(s.owners):
        if owner == 0:
            s.buildings[v] = 2
    for _ in range(4):
        s.dev_deck.remove(DevCard.VICTORY_POINT)
        s.dev_cards[0][DevCard.VICTORY_POINT] += 1
    game = Game(s)
    monkeypatch.setattr(cards, "choose", lambda *args: pytest.fail("bypassed tactic"))
    assert candidate().planner.act(game, game.legal_actions()) == A.KNIGHT
    game.step(A.KNIGHT)
    assert game.winner == 0


def test_fork_keeps_private_reply_history(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools"))
    from action_cards_match import fork

    game = position()
    trader = PortableBot(HARD).trader
    search = trader.negotiator
    search.observe(game.state.public_view(0))
    offer = next(move for move in game.legal_actions() if move >= A.OFFER)
    search.pending = (offer,)
    search.replies.beliefs.hard[1] = 0.5
    search.replies.estimates[offer, 1] = np.array([0.8, 0.2])
    other = fork(trader)
    cards.enable(other)
    assert other.planner.bot is other.negotiator.bot
    assert other.negotiator.replies is other.negotiator.ask
    game.state.offers = (offer,)
    other.negotiator.observe(game.state.public_view(0))
    assert other.negotiator.replies.beliefs.hard[1] == pytest.approx(0.2)
    assert search.pending == (offer,)
    assert search.replies.beliefs.hard[1] == 0.5
    game.state.accepted = (1,)
    search.observe(game.state.public_view(0))
    assert search.replies.beliefs.hard[1] == pytest.approx(0.8)
    assert other.negotiator.replies.beliefs.hard[1] == pytest.approx(0.2)


def test_no_card_and_before_roll_use_hard() -> None:
    game = position()
    bot = candidate().planner
    for phase in (Phase.PRE_ROLL, Phase.MAIN):
        s = game.state
        s.phase = phase
        s.dice_roll = 0 if phase == Phase.PRE_ROLL else 6
        if phase == Phase.MAIN:
            s.bought_this_turn = s.dev_cards[0].copy()
        game = Game(s)
        moves = [m for m in game.legal_actions() if m < A.ACTION_SPACE_SIZE]
        assert not cards.eligible(s.public_view(0), moves)
        assert bot.act(game, moves) == bot.bot.act(game, moves)
