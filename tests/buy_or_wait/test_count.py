"""Information boundary, coupled play and game-level inference."""
from math import inf
from random import Random

import pytest

from catan.engine import Game, Phase, actions as A
from catan.rl.turn_plans import play
from tools import buy_or_wait as exp
from tools import buy_or_wait_analysis as stats
from tools.next69 import HARD

SEED = exp.BASE + 400_000
requires_model = pytest.mark.skipif(
    exp.native._LIB is None or not HARD.exists(), reason="requires installed native Hard")


def position() -> Game:
    game = Game.new(seed=SEED, player_trades=True)
    while game.state.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
        game.step(game.legal_actions()[0])
    s = game.state
    s.phase, s.turn, s.dice_roll = Phase.MAIN, 17, 6
    s.resources = [[1, 1, 1, 2, 3], [0, 2, 0, 1, 0], [1, 0, 2, 0, 0], [0] * 5]
    s.bank = [19 - sum(column) for column in zip(*s.resources)]
    s.offers = (A.OFFER,)
    for p, card in [(1, 0), (2, 4)]:
        s.dev_cards[p][card] += 1
        s.dev_deck.remove(card)
    return Game(s)


@requires_model
def test_rule_ignores_real_hands_deck_and_rolls() -> None:
    a = position()
    b = a.clone()
    for hands in (b.state.resources, b.state.dev_cards):
        hands[1], hands[2] = hands[2], hands[1]
    b.state.dev_deck.reverse()
    b.state.rng.seed(SEED + 1)
    assert a.state.dev_deck != b.state.dev_deck
    assert a.state.rng.getstate() != b.state.rng.getstate()
    assert a.state.public_view(0) == b.state.public_view(0)
    results = []
    for g in (a, b):
        bot = exp.hard()
        move = bot.act(g, exp.room_moves(g))
        v = g.state.public_view(0)
        plan = exp.wait_plan(v, bot)
        x = exp.features(v, move == A.BUY_DEV, plan)
        model = dict(intercept=-1., weights=dict.fromkeys(x, 0.1))
        results.append((move, plan, x, stats.choose(model, x)))
    assert results[0] == results[1]
    assert set(results[0][2]) == {"points", "leader", "knights", "held", "rival_knights",
                                "army", "left", "hand", "city", "settlement", "builds_city",
                                "builds_settlement", "buy"}


def test_pair_keeps_the_deal_and_pairs_rolls_after_different_thefts() -> None:
    v = position().state.public_view(0)
    buy, wait = exp.branches(v, SEED + 2)
    other, _ = exp.branches(v, SEED + 3)
    assert buy.state.dev_deck != other.state.dev_deck
    for seat in range(4):
        assert buy.state.public_view(seat) == wait.state.public_view(seat)
    assert buy.state.public_view(0) == v
    assert buy.state.dev_deck == wait.state.dev_deck
    assert buy.state.rng.getstate() == wait.state.rng.getstate()
    assert buy.state.rng is not wait.state.rng
    buy.step(A.BUY_DEV)
    buy.step(A.END_TURN)
    play(wait, ())
    assert buy.state.dev_deck == wait.state.dev_deck[:-1]
    assert sum(wait.state.resources[0]) == sum(v.resources)
    dice = [Random(SEED + 4), Random(SEED + 4)]
    buy.state.rng.randrange(5)
    for game, stream in zip((buy, wait), dice):
        before = game.state.rng.getstate()
        exp.step(game, A.ROLL, stream)
        assert game.state.rng.getstate() == before
    assert buy.state.dice_roll == wait.state.dice_roll
    assert dice[0].getstate() == dice[1].getstate() != Random(SEED + 4).getstate()


def test_pair_finishes_after_complete_plan_with_fresh_seats(monkeypatch) -> None:
    g = position()
    v = g.state.public_view(0)
    city = next(m for m in g.legal_actions() if A.CITY <= m < A.DISCARD)
    monkeypatch.setattr(exp, "wait_plan", lambda *_: (city,))
    assert exp.eligible(v, g.legal_actions(), [city, A.BUY_DEV, A.END_TURN], None) is None
    assert exp.eligible(v, g.legal_actions(), [A.END_TURN], None) is None
    d = exp.eligible(v, g.legal_actions(), [city, A.END_TURN], None)
    assert d is not None and not d.buy
    seats = []
    calls = []

    def stop(game, bots, moves, deadline):
        calls.append((game.state.turn, len(game.state.dev_deck), game.state.buildings[city - A.CITY]))
        seats.extend(bots)
        game.state.max_turns = game.state.turn
        return A.END_TURN if A.END_TURN in moves else moves[0]

    monkeypatch.setattr(exp.finish, "__defaults__", (object,))  # The players of both branches
    monkeypatch.setattr(exp, "move_for", stop)
    exp.pair(d, SEED + 5, inf)
    assert calls[0] == (17, v.deck_size - 1, 1)
    assert calls[1] == (18, v.deck_size, 2)
    assert len(set(seats)) == 8


def test_ridge_and_clustered_comparison_with_draws() -> None:
    def row(buy, wins):
        return dict(seat=0, x=dict(buy=buy, points=5, city=2, army=0), winners=wins)

    loss = row(1, [(None, 0)] * 4)
    gain = row(1, [(0, 1)] * 4)
    tie = row(0, [(None, 2)] * 4)
    model = stats.fit([loss, tie])
    assert not stats.choose(model, loss["x"])
    assert stats.choose(dict(intercept=0, weights={}), gain["x"])
    games = [dict(eligible=2, decisions=[loss, loss]), dict(eligible=2, decisions=[gain, tie])]
    out = stats.summarize(games, model)
    assert out["all"]["gain"] == [25, -50, 100]
    assert out["all"]["wrong"][0] == 50
    assert out["all"]["hindsight"][0] == 50
    assert out["all"]["repeat"][0] == 100
    assert not out["passed"]
    assert stats.summarize(games[:1], model)["passed"]
