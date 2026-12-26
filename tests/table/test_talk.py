"""The parser on lines it was written against, on lines it was not, and against the tracked game."""
import pytest

from catan.table import talk
from catan.table.events import Event

from .talk_format import score
from .test_tracker import opening


def test_every_development_line_is_understood():
    lines, right, _, false, misses = score("devtalk.txt")
    assert right == lines and not false, misses


def test_heldout_talk_stays_understood():
    """178 of 183 on the first try. The five misses were fixed afterwards, so this only guards against regressions."""
    lines, right, talk_lines, false, misses = score("heldout.txt")
    assert lines == 183 and right >= 180 and false <= 1, misses


def heard(table, text, speaker=None):
    return talk.events(text, table, speaker)


def test_talk_becomes_events_of_the_game():
    table = opening()
    roll, = heard(table, "I rolled an eight!")
    assert roll.kind == "roll" and roll.total == 8 and roll.source == "voice" and roll.heard == "I rolled an eight!"
    table.add(roll)
    offer, = heard(table, "two sheep for an ore, Sam?")
    assert (offer.seat, offer.partner, offer.give, offer.take) == (None, 1, [0, 0, 2, 0, 0], [0, 0, 0, 0, 1])
    table.add(offer)
    assert table.now.offer.seat == 0
    yes, = heard(table, "deal")
    table.add(yes)
    assert table.now.offer.replies == {1: True}


def test_the_robber_finds_its_tile_from_the_board():
    table = opening()
    table.add(Event(kind="roll", total=7))
    tile = next(t for t in range(19) if table.victims(t, 0) and t != table.state.robber
                and sum((r, n) == (table.board.resources[t], table.board.numbers[t])
                        for r, n in zip(table.board.resources, table.board.numbers)) == 1)
    victim = table.victims(tile, 0)[0]
    place = table.place(tile).removeprefix("the ")
    event, = heard(table, f"robber on the {place}, stealing from {table.names[victim]}")
    assert event.tile == tile and event.victim == victim
    vague, = heard(table, f"I'm stealing from {table.names[victim]}")
    assert vague.tile is None and vague.victim == victim


@pytest.mark.parametrize("text", ["", "???", "a" * 300, "one two three four five", "for for for my your sheep", "sam sam sam"])
def test_odd_input_never_crashes(text):
    table = opening()
    table.add(Event(kind="roll", total=5))
    talk.events(text, table)
    talk.events(text, table, 2)
