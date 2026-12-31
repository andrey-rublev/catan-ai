"""Public rankings and the coupling of terminal comparisons."""
from math import inf
from random import Random

import pytest

from tools import regret_map_moves as moves
from tools.buy_or_wait import room_moves
from tools.regret_map_moves import HARD, player
from catan.engine import Game, Phase, actions as A

SEED = 2_899_000_000_000
installed = pytest.mark.skipif(moves.native._LIB is None or not HARD.exists(),
                               reason="needs installed native Hard")


def position() -> Game:
    game = Game.new(seed=SEED, player_trades=True)
    while game.state.turn == 0:
        game.step(game.legal_actions()[0])
    s = game.state
    s.phase, s.turn, s.dice_roll = Phase.MAIN, 21, 6
    s.resources = [[1, 1, 1, 2, 3], [0, 2, 0, 1, 0], [1, 1, 1, 0, 0], [0] * 5]
    s.bank = [19 - sum(col) for col in zip(*s.resources)]
    for seat, card in enumerate((0, 0, 4)):
        s.dev_deck.remove(card)
        s.dev_cards[seat][card] += 1
    return Game(s)


@installed
def test_alternatives_ignore_equal_size_hand_swaps_deck_and_future_dice() -> None:
    game = position()
    other = game.clone()
    s = other.state
    for hands in (s.resources, s.dev_cards):
        hands[1], hands[2] = hands[2], hands[1]
    s.dev_deck.reverse()
    s.rng.seed(SEED + 1)
    assert s.dev_deck != game.state.dev_deck
    assert s.rng.getstate() != game.state.rng.getstate()
    assert s.public_view(0) == game.state.public_view(0)

    def choices(g: Game) -> list:
        view = g.state.public_view(0)
        trader = player()
        listener = moves.OfferScores(trader)
        legal = room_moves(g)
        usual = trader.act(g, legal)
        out = [usual, listener.options]
        for action in (usual, A.END_TURN, next(m for m in legal if A.ROAD <= m < A.SETTLEMENT)):
            sets = moves.candidates(view, legal, action, listener.options if action == usual else [],
                                    trader.planner)
            for kind, allowed in sets.items():
                out.append(moves.alternative(kind, view, legal, action, allowed, trader.planner))
        return out

    assert choices(game) == choices(other)


def test_reply_redeal_preserves_commitments_and_public_state() -> None:
    game = position()
    game.step(A.OFFER)
    game.step(A.ACCEPT)
    view = game.state.public_view(2)
    assert view.accepted == (1,)
    assert room_moves(game) == [A.DECLINE, A.ACCEPT]
    for j in range(20):
        a, b = moves.redeal(view, SEED + 4 + 4 * j)
        assert a.state.public_view(2) == b.state.public_view(2) == view
        assert a.state.resources == b.state.resources
        assert a.state.resources[0][0] and a.state.resources[1][1]
        assert a.state.dev_deck == b.state.dev_deck
        assert a.state.rng.getstate() == b.state.rng.getstate()
        a.step(A.ACCEPT)
        b.step(A.DECLINE)
        for g in (a, b):
            g.step(A.DECLINE)
            assert A.CONFIRM + 1 in g.legal_actions()


@pytest.mark.parametrize("first", [A.KNIGHT, A.ROLL])
def test_knight_delay_keeps_initial_and_subsequent_dice(monkeypatch, first) -> None:
    game = position()
    game.state.phase, game.state.dice_roll = Phase.PRE_ROLL, 0
    view = game.state.public_view(0)
    deals, rolls, seats = [], [], []

    def observed(v, seed):
        pair = moves.branches(v, seed)
        for g in pair:
            s = g.state
            deals.append((s.resources, s.dev_cards, s.dev_deck, s.rng.getstate()))
        assert deals[0] == deals[1]
        return pair

    def scripted(g, bots, legal, deadline):
        if not seats or seats[-1] is not bots:
            rolls.append([])
            seats.append(bots)
        if g.state.phase == Phase.ROBBER:
            g.state.rng.randrange(5)
        if g.state.phase == Phase.MAIN:
            rolls[-1].append(g.state.dice_roll)
            if len(rolls[-1]) == 8:
                g.state.max_turns = g.state.turn
            return A.END_TURN
        return A.ROLL if A.ROLL in legal else legal[0]

    monkeypatch.setattr(moves, "redeal", observed)
    monkeypatch.setattr("tools.buy_or_wait.hard", object)
    monkeypatch.setattr("tools.buy_or_wait.move_for", scripted)
    d = moves.Decision(view, first, A.KNIGHT if first == A.ROLL else A.ROLL)
    moves.pair(d, SEED + 100, inf)
    assert len({id(bot) for table in seats for bot in table}) == 8
    assert len(rolls[0]) == 8 and rolls[0] == rolls[1]
    stream = Random(SEED + 101)
    assert rolls[0] == [stream.choice(tuple(i + j for i in range(1, 7) for j in range(1, 7)))
                        for _ in range(8)]


def test_offer_and_answer_are_binary_questions() -> None:
    g = position()
    v = g.state.public_view(0)
    opts = [(A.OFFER, -.03, .8), (A.OFFER + 1, -.01, .5)]
    assert moves.candidates(v, room_moves(g), A.END_TURN, opts, None)["offer"] == [A.OFFER + 1]
    assert not moves.candidates(v, room_moves(g), A.BUY_DEV, opts, None)
    g.step(A.OFFER)
    v = g.state.public_view(1)
    assert moves.candidates(v, room_moves(g), A.DECLINE, [], None) == {"answer": [A.ACCEPT]}
    assert not moves.candidates(v, [A.DECLINE], A.DECLINE, [], None)


@installed
def test_opening_runner_up_and_restricted_road_choice() -> None:
    game = Game.new(seed=SEED + 200, player_trades=True)
    seats = [player() for _ in range(4)]
    while game.state.turn == 0:
        bot = seats[game.current_player]
        legal = room_moves(game)
        usual = bot.act(game, legal)
        if game.current_player == 0 and game.state.phase == Phase.SETUP_SETTLEMENT:
            view = game.state.public_view(0)
            key = "first" if not view.setup_index else "second"
            allowed = moves.candidates(view, legal, usual, [], bot.planner)[key]
            result = moves.alternative(key, view, legal, usual, allowed, bot.planner)
            assert result.other in allowed and result.other != usual
        game.step(usual)

    game = position()
    roads = [m for m in room_moves(game) if A.ROAD <= m < A.SETTLEMENT]
    assert len(roads) >= 3
    view = game.state.public_view(0)
    assert moves.restricted_main(seats[0].planner, view, roads[1:]) in roads[1:]
