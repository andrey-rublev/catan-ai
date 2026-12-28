"""Dice luck comes from public steps, so it also works for replays saved before it existed."""
from math import sqrt
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from catan.engine import Board
from catan.server.app import create_app
from catan.server.history import capture
from catan.server.luck import CHANCES, dice_luck, payouts
from catan.server.room import Config, Room


def step(phase="PRE_ROLL", event="", owners=(), robber=0):
    row, buildings = [-1] * 54, [0] * 54
    for vertex, owner, building in owners:
        row[vertex], buildings[vertex] = owner, building
    return SimpleNamespace(phase=phase, event=event, owners=row, buildings=buildings, robber=robber,
                           visible_vp=[0, 0])


@pytest.fixture(scope="module")
def finished() -> tuple[Room, object]:
    room = Room(Config(seed=1729, seats=["army", "port", "road", "city"]), "A1234567", 42)
    while not room.game.is_over:
        room.advance(room.policies[room.game.current_player].choose(room.game))
    return room, capture(room)[0]


def test_one_roll_by_hand() -> None:
    board = Board.generate(1729)
    tile = next(t for t, number in enumerate(board.numbers) if number == 8)
    vertex = next(v for v, tiles in enumerate(board.vertex_tiles) if list(tiles) == [tile]
                  or tile in tiles)
    others = [t for t in board.vertex_tiles[vertex] if t != tile]
    steps = [step(owners=[(vertex, 0, 2)], robber=others[0] if others else -1),
             step("MAIN", "rolled 8")]
    due = {total: 0 for total in CHANCES}
    for t in others[1:] + [tile]:
        if board.numbers[t] in due:
            due[board.numbers[t]] += 2
    mean = sum(CHANCES[t] * n for t, n in due.items())
    deviation = sqrt(sum(CHANCES[t] * n * n for t, n in due.items()) - mean ** 2)
    mine, rival = dice_luck(steps, board)
    assert mine == dict(expected=round(mean, 2), spread=round(deviation, 2))
    assert rival == dict(expected=0, spread=0)
    assert sum(CHANCES.values()) == pytest.approx(1)


def test_only_rolls_count() -> None:
    board = Board.generate(1729)
    owners = [(v, 0, 1) for v in range(6)]
    knight = [step(owners=owners), step("MOVE_ROBBER", "played a Knight", owners)]
    assert dice_luck(knight, board) == [dict(expected=0, spread=0)] * 2


def test_payouts_match_a_whole_game(finished) -> None:
    """The dice that came up must pay what the game paid, unless the bank ran out."""
    room, replay = finished
    board = Board.generate(replay.seed, separate_red=replay.separate_red)
    paid, rolls = [0] * 4, 0
    for before, after in zip(replay.steps, replay.steps[1:]):
        if after.event.startswith("rolled "):
            assert before.phase == "PRE_ROLL"
            rolls += 1
            paid = [a + b for a, b in zip(paid, payouts(before, board, 4)[after.dice_roll])]
    earned = [sum(row) for row in replay.recap.earned]
    assert rolls == sum(replay.recap.rolls)
    assert all(due >= got for due, got in zip(paid, earned))
    assert sum(paid) - sum(earned) <= 5


def test_served_but_never_stored(finished, tmp_path: Path) -> None:
    room, replay = finished
    replay.save(tmp_path, room.code)
    with TestClient(create_app(games=tmp_path)) as client:
        luck = client.get(f"/api/history/{room.code}").json()["luck"]
        exported = client.get(f"/api/history/{room.code}/export").json()
        assert client.post("/api/history/import", json=exported).status_code == 200
    assert "luck" not in exported
    assert len(luck) == 4 and all(row["expected"] > 0 and row["spread"] > 0 for row in luck)
