"""How the dice treated each seat, from the public steps of a finished game."""
from __future__ import annotations

from itertools import pairwise
from math import sqrt
from typing import TYPE_CHECKING

from catan.engine import Board

if TYPE_CHECKING:
    from .history import Step

CHANCES = {total: (6 - abs(total - 7)) / 36 for total in range(2, 13)}


def payouts(step: Step, board: Board, seats: int) -> dict[int, list[int]]:
    """Cards due to each seat for every total, ignoring an empty bank."""
    due = {total: [0] * seats for total in CHANCES}
    for vertex, (owner, building) in enumerate(zip(step.owners, step.buildings)):
        if owner < 0 or not building:
            continue
        for tile in board.vertex_tiles[vertex]:
            if tile != step.robber and board.numbers[tile] in CHANCES:
                due[board.numbers[tile]][owner] += building
    return due


def dice_luck(steps: list[Step], board: Board) -> list[dict[str, float]]:
    """The average income of the rolls that were made, and its standard deviation, per seat.

    Each roll is averaged over all 36 dice with the sites and robber as they stood just before it.
    """
    seats = len(steps[0].visible_vp)
    expected, variance = [0.0] * seats, [0.0] * seats
    for before, after in pairwise(steps):
        if before.phase != "PRE_ROLL" or not after.event.startswith("rolled "):
            continue
        due = payouts(before, board, seats)
        for p in range(seats):
            mean = sum(CHANCES[total] * row[p] for total, row in due.items())
            expected[p] += mean
            variance[p] += sum(CHANCES[total] * (row[p] - mean) ** 2 for total, row in due.items())
    return [dict(expected=round(mean, 2), spread=round(sqrt(var), 2))
            for mean, var in zip(expected, variance)]
