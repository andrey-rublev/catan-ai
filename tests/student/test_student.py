"""The student's fast arithmetic, and the search that uses it. Its weights here are made up."""
from dataclasses import replace

import numpy as np
import pytest

from catan.engine import Game, Phase, actions as A
from catan.rl import native
from catan.rl.offer_student import Student, student_offers
from catan.rl.trading import room_moves
from tools.next69 import hard
from tools.student import income

pytestmark = pytest.mark.skipif(native._LIB is None, reason="needs the compiled library")
SEED = 2_870_000_400_000


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    rng, file = np.random.default_rng(0), tmp_path_factory.mktemp("student") / "made_up.npz"
    sizes = [1704, 24, 8, 1]
    np.savez(file, **{f"w{i}": rng.normal(0, .2, (sizes[i + 1], sizes[i])).astype(np.float32) for i in range(3)},
             **{f"b{i}": rng.normal(0, .2, sizes[i + 1]).astype(np.float32) for i in range(3)})
    return file


def positions(count: int):
    """Games in which the player to move could make an offer."""
    found, bots, seed = [], [hard() for _ in range(4)], SEED
    game = Game.new(4, seed=seed, player_trades=True)
    while len(found) < count:
        moves, s = room_moves(game), game.state
        if s.turn >= 8 and s.phase == Phase.MAIN and s.pending_offer is None and moves[-1] >= A.OFFER:
            found.append((game.clone(), moves))
        game.step(moves[0] if len(moves) == 1 else bots[game.current_player].act(game, moves))
        if game.is_over:
            seed += 1
            game = Game.new(4, seed=seed, player_trades=True)
    return found


@pytest.fixture(scope="module")
def some():
    return positions(12)


def test_matches_the_network_it_was_trained_as(path, some):
    student = Student(path)
    with np.load(path) as w:
        for game, _ in some:
            x = native.turns(game.state.public_view(game.current_player), 200, 4)[1]
            h = np.concatenate((x, income(x)), 1)
            for i in range(3):
                h = h @ w[f"w{i}"].T + w[f"b{i}"]
                h = np.maximum(h, 0) if i < 2 else h
            np.testing.assert_allclose(student(x), 1 / (1 + np.exp(-h[:, 0])), atol=2e-5)


def test_offers_are_legal_and_ignore_hidden_hands(path, some):
    def choose(game, moves):
        bot = hard()
        student_offers(bot, path)
        return bot.act(game, moves)

    for game, moves in some:
        move = choose(game, moves)
        assert move in moves
        other = game.clone()
        a, b = [q for q in range(4) if q != game.current_player][:2]
        hands = other.state.resources
        if sum(hands[a]) == sum(hands[b]):
            hands[a], hands[b] = hands[b], hands[a]
        other.state.dev_deck.reverse()
        assert choose(other, moves) == move


def test_the_full_network_has_the_last_word(path, some):
    bot = hard()
    student_offers(bot, path)
    search = bot.negotiator
    asked = []
    full = search.full
    search.full = lambda x: asked.append(len(x)) or full(x)
    for game, moves in some:
        view = game.state.public_view(game.current_player)
        offer = search.propose(view, moves, A.END_TURN)
        assert offer == A.END_TURN or search.agreed[0] == offer and search.agreed[1] > 0
        assert search.values is not search.full
    assert asked
    view = replace(view, pending_offer=max(moves), accepted=())
    search.respond(view, [A.CANCEL])
    assert search.values is not search.full
