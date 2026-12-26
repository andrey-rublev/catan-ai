"""The camera path behind the networks, with readings made up from known scenes, and one drawn photo read for real."""
import numpy as np
import pytest

pytest.importorskip("cv2")

from catan.engine import Board
from catan.table.events import Event
from catan.table.session import Session
from catan.table.tracker import Island, Start
from catan.table.vision.geometry import CORNERS, project
from catan.table.vision.read import Missing, island, look
from catan.table.vision.render import random_scene, render
from catan.table.vision.watch import Watcher

from .film import NAMES, PAINT, ideal, ideal_eyes, play


@pytest.mark.parametrize("seed", [1, 2])
def test_a_filmed_game_is_followed_without_wrong_entries(seed):
    count = play(seed, ideal_eyes(seed), turns=16, speech=.5)
    assert count["wrong entries"] == 0 and count["false questions"] == 0
    for kind in ("roll", "settlement", "city", "road"):
        assert count[kind, "missed"] == 0
        assert count[kind, "alone"] >= .9 * count[kind, "all"]


def table():
    board = Board.generate(3)
    session = Session(Start(island=Island.of(board), players=NAMES, colors=PAINT, me=0))
    scene = random_scene(np.random.default_rng(1), pieces=0)
    scene.dice = ()
    scene.resources, scene.numbers, scene.robber = list(board.resources), list(board.numbers), session.tracker.state.robber
    return session, Watcher(PAINT), scene


def watch(session, watcher, scene, looks=6, change=None):
    rng, out = np.random.default_rng(0), []
    for _ in range(looks):
        reading = ideal(scene, rng)
        if change:
            change(reading)
        for event in watcher.judge(reading, session.tracker).events:
            out.append(session.report(event))
    return out


def test_a_covered_corner_says_nothing_and_a_denied_piece_stays_away():
    session, watcher, scene = table()
    watch(session, watcher, scene)
    scene.owners[20], scene.buildings[20] = 0, 1  # Red, Alex's colour.

    def hide(reading):
        reading.see_vertices[:] = .2

    assert watch(session, watcher, scene, change=hide) == []
    assert "recorded" in watch(session, watcher, scene)
    assert session.tracker.state.owners[20] == 0
    session.undo()
    assert "recorded" not in watch(session, watcher, scene, looks=30)
    session.enter(Event(kind="settlement", site=20))
    assert session.tracker.state.owners[20] == 0


def test_another_island_is_not_followed():
    session, watcher, scene = table()
    scene.owners[20], scene.buildings[20] = 0, 1
    scene.resources = scene.resources[::-1]
    scene.numbers = [4] * 19
    assert watch(session, watcher, scene) == []


def test_a_drawn_photo_is_read():
    rng = np.random.default_rng(12)
    photo = render(random_scene(rng, pieces=0), rng, size=(1200, 900), hands=0)
    try:
        reading = look(photo.image)
    except Missing:
        pytest.skip("The networks are not here")
    assert reading is not None
    truth = project(photo.homography, CORNERS)
    found = project(reading.homography, CORNERS)
    assert np.linalg.norm(truth[:, None] - found[None], axis=2).min(1).max() < 25
    guess = island(reading)
    assert sorted(guess.resources) == sorted(photo.scene.resources)
