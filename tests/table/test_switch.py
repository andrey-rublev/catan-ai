"""Switching between manual and automatic input at any moment, without losing, repeating or guessing a move."""
import json
from threading import Event as Signal

from fastapi.testclient import TestClient
import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

pytest.importorskip("cv2")

from catan.server import table_api as api
from catan.table.events import Event
from catan.table.session import Session
from catan.table.speech import Heard
from catan.table.tracker import Start
from catan.table.vision import read
from catan.table.vision.watch import SETTLE, Watcher

from .film import NAMES, PAINT, ideal
from .test_api import setup_done, start, web  # noqa: F401
from .test_session import played, roll
from .test_watch import table, watch


# ---- The session and the watcher ------------------------------------------------------------------------------------

def followed(moves: int = 40):
    """A game entered by hand, and the table as it lies there."""
    session, _ = played(moves)
    _, _, scene = table()
    return session, Watcher(PAINT), show(session, scene)


def show(session, scene):
    """Lay the table out as the log has it."""
    s = session.tracker.state
    paint = [read.COLORS.index(c) for c in PAINT]
    scene.resources, scene.numbers, scene.robber = list(s.board.resources), list(s.board.numbers), s.robber
    scene.owners = [paint[o] if o >= 0 else -1 for o in s.owners]
    scene.roads = [paint[o] if o >= 0 else -1 for o in s.roads]
    scene.buildings = list(s.buildings)
    return scene


def aged(session, seconds: float = 2 * SETTLE) -> None:
    session.tracker.log[:] = [e.model_copy(update=dict(time=e.time and e.time - seconds)) for e in session.tracker.log]


def looks(session, watcher, scene, n: int = 12):
    rng = np.random.default_rng(1)
    for _ in range(n):
        look = watcher.judge(ideal(scene, rng), session.tracker)
        for event in look.events:
            session.report(event)
    return look


def test_moves_entered_by_hand_are_known_when_the_camera_comes_on():
    session, watcher, scene = followed()
    aged(session)
    last = next(e.total for e in reversed(session.tracker.log) if e.kind == "roll")
    low = max(1, last - 6)
    scene.dice = (low, last - low)  # Still lying there from the last turn.
    before = session.tracker.save()
    look = looks(session, watcher, scene, 25)
    assert look.compared and not look.differences and not session.questions
    assert session.tracker.save() == before


def test_a_difference_at_switching_on_is_asked_and_never_guessed():
    session, watcher, scene = followed()
    aged(session)
    before = session.tracker.save()
    s = session.tracker.state
    free = next(e for e in session.tracker.road_sites(s.turn_player))
    scene.roads[free] = read.COLORS.index(PAINT[s.turn_player])  # Built while the camera was off.
    gone = next(v for v in range(54) if s.buildings[v])
    scene.owners[gone], scene.buildings[gone] = -1, 0
    scene.dice = (1, 1) if session.tracker.state.dice_roll != 2 else (6, 6)
    look = looks(session, watcher, scene, 25)
    assert session.tracker.save() == before
    # Every difference is either a question or stands in the list.
    asked = {(q.event.kind, q.event.site) for q in session.questions}
    listed = {(d.event.kind, d.event.site) for d in look.differences if d.event}
    assert ("road", free) in asked | listed and "roll" in {kind for kind, _ in asked}
    missing = [d for d in look.differences if d.index is not None]
    assert len(missing) == 1 and session.tracker.log[missing[0].index].site == gone


def test_a_move_entered_just_before_switching_on_has_to_be_on_the_table():
    session, _, scene = table()
    session.enter(Event(kind="settlement", site=20))
    look = looks(session, Watcher(PAINT), scene)
    assert not look.waiting and [d.index for d in look.differences] == [0]


def test_the_robber_and_a_wrong_colour_are_differences_too():
    session, watcher, scene = followed()
    aged(session)
    before = session.tracker.save()
    s = session.tracker.state
    scene.robber = (s.robber + 5) % 19
    v = next(v for v in range(54) if s.buildings[v])
    scene.owners[v] = read.COLORS.index(PAINT[(s.owners[v] + 1) % 4])
    look = looks(session, watcher, scene, 25)
    assert session.tracker.save() == before
    texts = " ".join(d.text for d in look.differences)
    assert "The robber stands on" in texts and "looks like" in texts


def test_a_piece_tapped_in_first_and_placed_later_is_one_move():
    session, watcher, scene = table()
    looks(session, watcher, scene)
    session.enter(Event(kind="settlement", site=20))
    look = looks(session, watcher, scene, 8)
    assert look.waiting and not look.differences  # The hand is still on its way.
    show(session, scene)
    looks(session, watcher, scene, 20)
    assert [e.kind for e in session.tracker.log] == ["settlement"] and not session.questions


def test_a_piece_taken_back_by_hand_is_not_recorded_again():
    session, watcher, scene = table()
    session.enter(Event(kind="settlement", site=20))
    show(session, scene)
    looks(session, watcher, scene)
    session.undo()
    looks(session, watcher, scene, 60)
    assert not session.tracker.log and not session.questions
    session._denied = [no.model_copy(update=dict(time=no.time - 100)) for no in session._denied]
    looks(session, watcher, scene, 30)
    assert not session.tracker.log and session.questions[0].event.site == 20  # It still stands there, so ask.


def test_the_robber_tapped_before_it_moves():
    session, watcher, scene = followed()
    looks(session, watcher, scene)
    while session.tracker.state.phase.name == "PRE_ROLL":
        session.enter(roll(7, "manual", 1, 0), True)
    while any(session.tracker.now.pending):
        seat = next(i for i, n in enumerate(session.tracker.now.pending) if n)
        session.enter(Event(kind="discard", seat=seat, cards=list(session.tracker.belief.best()[seat] * 0)), True)
    before = session.tracker.state.robber
    tile = next(t for t in range(19) if t != before and not session.tracker.victims(t, session.tracker.state.turn_player))
    session.enter(Event(kind="robber", tile=tile), True)
    entries = len(session.tracker.log)
    looks(session, watcher, scene, 20)  # The wooden robber has not moved yet.
    assert not session.questions
    scene.robber = tile
    looks(session, watcher, scene, 20)
    assert len(session.tracker.log) == entries and session.tracker.state.robber == tile and not session.questions


def test_a_roll_tapped_in_long_before_the_dice_are_seen():
    session, _ = played(30)
    session.enter(roll(8, "manual", 1, 100))
    entries = len(session.tracker.log)
    assert session.report(roll(8, "camera", .99, 130)) == "confirmed"
    assert len(session.tracker.log) == entries
    # The camera has seen this roll now, so other dice are the next one.
    assert session.report(roll(5, "camera", .99, 160)) == "recorded"


def test_other_dice_than_the_ones_tapped_in_are_asked_about():
    session, _ = played(30)
    session.enter(roll(8, "manual", 1, 100))
    entries = len(session.tracker.log)
    assert session.report(roll(5, "camera", .99, 130)) == "asked"
    assert len(session.tracker.log) == entries


def test_a_photo_fills_the_start_and_the_game_goes_on_from_there():
    session, _, _ = followed()
    s = session.tracker.state
    position = dict(owners=s.owners, buildings=s.buildings, roads=s.roads, robber=s.robber, counts=[0] * 4, hand=[0] * 5,
                    dev_counts=[0] * 4, dev_cards=[0] * 5, knights=[0] * 4, longest_road=None, largest_army=None,
                    turn_player=0, rolled=False)
    new = Session(Start(island=session.tracker.start.island, players=NAMES, colors=PAINT, me=0, position=position))
    new.enter(Event(kind="roll", total=6))
    _, _, scene = table()
    look = looks(new, Watcher(PAINT), show(new, scene), 20)
    assert len(new.tracker.log) == 1 and not new.questions and not look.differences


def test_switching_off_takes_suggestions_along_but_not_typed_ones():
    session, _ = played(30)
    log = session.tracker.save()
    session.report(roll(8, "camera", .7, 0))
    session.report(Event(kind="robber", tile=3, source="voice", confidence=.75))
    session.report(Event(kind="road", source="voice", confidence=.9, typed=True))
    assert len(session.questions) >= 2
    session.quiet({"camera", "voice"})
    assert [q.event.typed for q in session.questions] == [True] and session.tracker.save() == log
    assert all(n["typed"] for n in session.notes)


# ---- The server -----------------------------------------------------------------------------------------------------

def switch(client, url, key, auto=True, **more):
    return client.post(url + "/mode", headers=key, json=dict(auto=auto, **more))


def sensor(client, url, made, role):
    socket = client.websocket_connect(url + "/live")
    return socket, json.dumps({"role": role, "token": made["token"]})


SOUND = np.concatenate([np.zeros(8000), np.random.default_rng(1).normal(0, .2, 9000), np.zeros(16000)])
SPOKEN = (SOUND * 32767).astype("<i2").tobytes()


class Slow:
    """A recogniser that is still thinking when somebody touches the switch."""

    name = "slow"

    def __init__(self, text: str):
        self.text, self.busy, self.go = text, Signal(), Signal()

    def hear(self, samples, names=()):
        self.busy.set()
        assert self.go.wait(10)
        return Heard(self.text, 1.)

    def close(self):
        pass


def test_nothing_may_watch_or_listen_in_manual(web):
    client, ears, _ = web
    url, key, made = start(client)
    ears.append(Slow("eight"))
    assert made["auto"] is False and made["agreed"] is False
    for role in ("camera", "voice"):
        socket, hello = sensor(client, url, made, role)
        with socket:
            socket.send_text(hello)
            with pytest.raises(WebSocketDisconnect) as closed:
                socket.receive_json()
            assert closed.value.code == api.SWITCHED_OFF
    assert not any(client.get(url, headers=key).json()["live"].values())


def test_consent_is_asked_once_per_game(web, tmp_path):
    client, ears, folder = web
    url, key, _ = start(client)
    assert switch(client, url, key).status_code == 409
    assert switch(client, url, key, agreed=True).json()["auto"]
    assert switch(client, url, key, False).json()["agreed"]
    assert switch(client, url, key).json()["auto"]
    other, its_key, _ = start(client)
    assert switch(client, other, its_key).status_code == 409  # Another game has other people.
    from fastapi import FastAPI
    app = FastAPI()
    app.include_router(api.routes(folder, tmp_path, lambda: ears[0]))
    with TestClient(app) as again:  # After a restart nothing listens, but nobody is asked again.
        shot = again.get(url, headers=key).json()
        assert shot["agreed"] and not shot["auto"]


def test_words_still_being_understood_do_not_reach_a_manual_game(web):
    client, ears, folder = web
    url, key, made = start(client)
    setup_done(client, url, key)
    client.post(url + "/media", headers=key, json={"keep": True})
    ears.append(Slow("I rolled an eight"))
    switch(client, url, key, agreed=True)
    socket, hello = sensor(client, url, made, "voice")
    with socket:
        socket.send_text(hello)
        socket.receive_json()
        socket.send_bytes(SPOKEN)
        assert ears[0].busy.wait(10)
        before = client.get(url, headers=key).json()
        manual = switch(client, url, key, False).json()
        assert not manual["live"]["voice"]  # The label goes at once, not when the words are done.
        # Back at once: the old words still belong to the time before.
        switch(client, url, key)
        ears[0].go.set()
        with pytest.raises(WebSocketDisconnect):
            socket.receive_json()
    after = client.get(url, headers=key).json()
    assert after["log"] == manual["log"] == before["log"] and not after["questions"] and not after["notes"]
    assert not after["live"]["voice"] and not (folder / "media").exists()


@pytest.fixture
def scene_camera(monkeypatch):
    """The camera sees whatever ``seen["scene"]`` holds."""
    seen = dict(scene=None, busy=Signal(), go=Signal())
    seen["go"].set()
    rng = np.random.default_rng(0)

    def look(image):
        seen["busy"].set()
        assert seen["go"].wait(10)
        return ideal(seen["scene"], rng)

    monkeypatch.setattr(api, "picture", lambda data: np.zeros((720, 960, 3), np.uint8))
    monkeypatch.setattr(read, "look", look)
    return seen


def frames(socket, n):
    for _ in range(n):
        socket.send_bytes(b"x" * 200)
        look = socket.receive_json()
    return look


def test_a_picture_still_being_read_does_not_reach_a_manual_game(web, scene_camera):
    client, _, _ = web
    url, key, made = start(client)
    _, _, scene = table()
    scene.resources, scene.numbers = made["board"]["resources"], made["board"]["numbers"]
    scene.robber, scene_camera["scene"] = made["robber"], scene
    switch(client, url, key, agreed=True)
    socket, hello = sensor(client, url, made, "camera")
    with socket:
        socket.send_text(hello)
        assert frames(socket, 6)["found"]
        scene.owners[20], scene.buildings[20] = read.COLORS.index("red"), 1
        frames(socket, 2)  # Not enough yet to record it.
        assert client.get(url, headers=key).json()["entries"] == 0
        scene_camera["go"].clear()
        scene_camera["busy"].clear()
        socket.send_bytes(b"x" * 200)
        assert scene_camera["busy"].wait(10)
        shot = switch(client, url, key, False).json()
        assert shot["look"] is None
        scene_camera["go"].set()
        with pytest.raises(WebSocketDisconnect):
            while True:
                socket.receive_json()
    shot = client.get(url, headers=key).json()
    assert shot["entries"] == 0 and not shot["questions"] and shot["look"] is None and not shot["live"]["camera"]


def test_a_whole_round_trip_in_the_middle_of_a_turn(web, scene_camera):
    client, _, _ = web
    url, key, made = start(client)
    _, _, scene = table()
    scene_camera["scene"] = scene

    def lay(shot):
        paint = [read.COLORS.index(c) for c in shot["colors"]]
        scene.resources, scene.numbers, scene.robber = shot["board"]["resources"], shot["board"]["numbers"], shot["robber"]
        scene.owners = [paint[o] if o >= 0 else -1 for o in shot["owners"]]
        scene.roads = [paint[o] if o >= 0 else -1 for o in shot["roads"]]
        scene.buildings = list(shot["buildings"])

    shot = client.post(url + "/enter", headers=key, json={"event": {"kind": "settlement", "site": 20}}).json()
    client.post(url + "/undo", headers=key)
    shot = client.post(url + "/redo", headers=key).json()
    lay(shot)
    road, other = shot["sites"]["road"][:2]
    scene.roads[road] = read.COLORS.index("red")  # Placed, but in no log yet.
    switch(client, url, key, agreed=True)
    socket, hello = sensor(client, url, made, "camera")
    with socket:
        socket.send_text(hello)
        frames(socket, 10)
        shot = client.get(url, headers=key).json()
        assert shot["entries"] == 1 and [q["kind"] for q in shot["questions"]] == ["road"]
        manual = switch(client, url, key, False).json()  # With the suggestion still open.
    assert not manual["auto"] and not manual["questions"] and manual["log"] == shot["log"]
    assert client.post(url + "/answer", headers=key, json={"id": shot["questions"][0]["id"], "yes": True}).status_code == 410
    shot = client.post(url + "/enter", headers=key, json={"event": {"kind": "road", "site": road}}).json()
    assert shot["entries"] == 2
    switch(client, url, key)
    socket, hello = sensor(client, url, made, "camera")
    with socket:
        socket.send_text(hello)
        look = frames(socket, 20)
        assert look["compared"] and not look["differences"]
        shot = client.get(url, headers=key).json()
        assert shot["entries"] == 2 and not shot["questions"]
        # A tap while the camera watches, then the piece.
        site = shot["sites"]["settlement"][0]
        lay(client.post(url + "/enter", headers=key, json={"event": {"kind": "settlement", "site": site}}).json())
        frames(socket, 20)
        shot = client.get(url, headers=key).json()
        assert shot["entries"] == 3 and not shot["questions"]
    for left in (2, 1, 0):  # Undo still reaches the start.
        assert client.post(url + "/undo", headers=key).json()["entries"] == left


def test_one_sensor_goes_off_and_the_other_stays(web, scene_camera):
    client, ears, _ = web
    url, key, made = start(client)
    _, _, scene = table()
    scene_camera["scene"] = scene
    ears.append(Slow("nothing much"))
    switch(client, url, key, agreed=True)
    eye, hello = sensor(client, url, made, "camera")
    ear, greeting = sensor(client, url, made, "voice")
    with eye, ear:
        eye.send_text(hello)
        ear.send_text(greeting)
        assert ear.receive_json()["ready"]
        frames(eye, 1)
        switch(client, url, key, off="camera")
        with pytest.raises(WebSocketDisconnect):
            frames(eye, 1)
        shot = client.get(url, headers=key).json()
        assert shot["auto"] and shot["live"]["voice"]


def test_a_camera_that_dropped_out_asks_about_what_it_missed(web, scene_camera):
    client, _, _ = web
    url, key, made = start(client)
    _, _, scene = table()
    scene.resources, scene.numbers = made["board"]["resources"], made["board"]["numbers"]
    scene.robber, scene_camera["scene"] = made["robber"], scene
    switch(client, url, key, agreed=True)
    for lap in range(2):
        socket, hello = sensor(client, url, made, "camera")
        with socket:
            socket.send_text(hello)
            frames(socket, 10)
        scene.owners[20], scene.buildings[20] = read.COLORS.index("red"), 1  # While the camera was away.
    shot = client.get(url, headers=key).json()
    assert shot["entries"] == 0 and [q["kind"] for q in shot["questions"]] == ["settlement"]
