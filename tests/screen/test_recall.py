"""What the rivals hold, carried from look to look."""
import numpy as np
import pytest

from catan.table.belief import Belief
from catan.table.recall import Recall, Table

ME = [1, 0, 0, 0, 0]


def table(rivals, turn=1, roll=None):
    hands = np.array([*rivals, ME])
    return Table(hands.sum(1).tolist(), (19 - hands.sum(0)).tolist(), ME, turn, roll)


def look(recall, now, demand=None, spender=0, times=2, showed=None):
    for _ in range(times):
        fresh = Belief.deal(now.counts, {len(now.counts) - 1: now.hand}, now.bank, np.random.default_rng(0))
        belief = recall.update(now, fresh, demand, spender, showed)
    return belief


@pytest.fixture
def start():
    recall = Recall()
    look(recall, table([[0] * 5, [0] * 5]))
    return recall


def test_a_roll_and_a_purchase_are_followed(start):
    pays = np.array([[2, 0, 0, 0, 0], [0, 0, 1, 1, 0], [0] * 5])
    after = look(start, table([[2, 0, 0, 0, 0], [0, 0, 1, 1, 0]], roll=(1, 8)), pays)
    assert after.chance((after.hands[:, 0] == [2, 0, 0, 0, 0]).all(1)) > .99
    spent = look(start, table([[2, 0, 0, 0, 0], [0, 0, 0, 1, 0]], roll=(1, 8)), pays, spender=1)
    assert spent.chance((spent.hands[:, 1] == [0, 0, 0, 1, 0]).all(1)) > .99


def test_cards_in_flight_are_forgotten(start):
    pays = np.array([[2, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0] * 5])
    look(start, table([[1, 0, 0, 0, 0], [0, 0, 0, 0, 0]]), times=1)
    after = look(start, table([[2, 0, 0, 0, 0], [0, 0, 1, 0, 0]], roll=(1, 8)), pays)
    assert after.chance((after.hands[:, 0] == [2, 0, 0, 0, 0]).all(1)) > .99


def test_every_guess_fits_what_everybody_sees(start):
    look(start, table([[2, 1, 0, 0, 1], [0, 2, 1, 1, 0]], roll=(1, 8)), np.array([[2, 1, 0, 0, 1], [0, 2, 1, 1, 0], [0] * 5]))
    now = table([[2, 1, 0, 0, 0], [0, 2, 1, 1, 1]], turn=2, roll=(1, 8))  # Something was stolen.
    after = look(start, now, spender=1)
    assert (after.hands.sum(2) == now.counts).all() and (after.hands.sum(1) == 19 - np.array(now.bank)).all()
    assert (after.hands >= 0).all()


def test_an_offer_shows_cards():
    recall, now = Recall(), table([[1, 0, 0, 1, 1], [1, 2, 1, 0, 0]])
    after = look(recall, now, showed=(0, [0, 0, 0, 1, 0]))
    assert (after.hands[:, 0, 3] >= 1).all()
