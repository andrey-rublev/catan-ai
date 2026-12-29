"""Elsewhere a rival may hold more point cards than our rules allow. Our AI must still be able to guess the hidden cards."""
from pathlib import Path
from random import Random
import sys

import pytest

from catan.engine import Game, Phase

sys.path.insert(0, str(Path(__file__).parents[2] / "tools/rivals"))
from common import fit_points
from catan.rl.search import determinize


def late_game(deck: int, held: int, own_points: int = 0) -> Game:
    """Seat 1 shows 8 points and holds ``held`` cards. The knights are out, and only point cards and ``deck`` others are unseen."""
    game = Game.new(4, seed=3)
    s = game.state
    s.phase, s.setup_index, s.turn, s.dice_roll = Phase.MAIN, 8, 60, 6
    s.current_player = s.turn_player = 0
    for v in (0, 10, 20, 30):
        s.owners[v], s.buildings[v] = 1, 2
    s.knights = [4, 4, 3, 3]
    s.dev_cards[0][4] = own_points
    s.dev_cards[1] = [held, 0, 0, 0, 0]
    s.dev_deck = [0] * deck
    return game


@pytest.mark.parametrize("deck,held,own", [(0, 5, 0), (1, 4, 0), (0, 3, 1)])
def test_too_many_points_fit(deck, held, own):
    s = late_game(deck, held, own).state
    with pytest.raises(IndexError):
        determinize(s.public_view(0), Random(1))
    fit_points(s, 0)
    for seed in range(20):
        world = determinize(s.public_view(0), Random(seed)).state
        assert world.dev_cards[1][4] <= 1 and all(n >= 0 for row in world.dev_cards for n in row)
        assert [sum(row) for row in world.dev_cards] == [sum(row) for row in s.dev_cards]
        assert world.dev_cards[1][4] + world.dev_deck.count(4) == 5 - own


def test_a_position_that_fits_is_left_alone():
    s = late_game(8, 2).state
    fit_points(s, 0)
    assert len(s.dev_deck) == 8 and s.dev_cards[1] == [2, 0, 0, 0, 0]
