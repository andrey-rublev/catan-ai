"""No game simulations or model loads. Use real seat observations and controlled scores."""
from datetime import date, timedelta
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
import pytest

from catan.engine import Phase
from catan.server import coach, game_review, habits, mistakes, puzzle_api
from catan.server.app import create_app
from catan.server.room import Config, Room

URL = "/api/puzzles/mistakes"
DAY = date(2026, 12, 29)


def solo() -> Room:
    return Room(Config(seats=["human"] + ["random"]*3, seed=123456789), "AABBCCDD", 777)


def opening(room: Room) -> mistakes.Position:
    legal = room.game.legal_actions()
    return mistakes.position(room.game.state.public_view(0), legal, dict(
        moves=[dict(id=legal[0], chance=.21), dict(id=legal[1], chance=.37)],
        reason="Practice marker"))


def test_same_position_after_hidden_swap() -> None:
    room = solo()
    s = room.game.state
    s.resources[1][0] = s.resources[2][1] = 1
    s.bank[0] -= 1
    s.bank[1] -= 1
    s.dev_cards[1][0] = s.dev_cards[2][4] = 1
    s.dev_deck.remove(0)
    s.dev_deck.remove(4)
    before = opening(room).model_dump_json()
    s.resources[1], s.resources[2] = s.resources[2], s.resources[1]
    s.dev_cards[1], s.dev_cards[2] = s.dev_cards[2], s.dev_cards[1]
    s.dev_deck.reverse()
    s.rng.seed(555)
    assert before == opening(room).model_dump_json()
    assert not any(k in before for k in ["dev_deck", "seed", "rng", "token", room.code])
    assert mistakes.Position.model_validate_json(before) == opening(room)


def test_stream_and_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    room = solo()
    token = next(iter(room.tokens))
    room.advance(room.game.legal_actions()[0])
    room.save(tmp_path)
    load = Room.load

    def finished(path: Path) -> Room:
        r = load(path)
        r.game.state.phase = Phase.OVER
        return r

    monkeypatch.setattr(Room, "load", staticmethod(finished))
    monkeypatch.setattr(coach, "advisor", lambda *args: SimpleNamespace(kind="neural"))
    monkeypatch.setattr(coach, "shortlist", lambda p, v, legal: legal[:2])
    monkeypatch.setattr(coach, "paired", lambda *args: np.tile([.21, .37], (args[-1], 1)))
    path = tmp_path / mistakes.FILE
    cookie = None
    for _ in range(2):
        with TestClient(create_app(tmp_path, games=tmp_path)) as client:
            if cookie:
                client.cookies.set(habits.COOKIE, cookie, domain="testserver.local", path="/api")
            client.get(URL)
            cookie = client.cookies[habits.COOKIE]
            with client.websocket_connect(f"/api/games/{room.code}/review") as ws:
                ws.send_text(token)
                for stage in ("screen", "verify", "done"):
                    data = ws.receive_json()
                    assert data["status"] == stage and "_positions" not in data
                assert data["practice"]
            raw = path.read_text()
            assert all(k not in raw for k in (room.code, token, cookie, "seed", "dev_deck", "rng"))
            assert client.get(URL).json()["due"] == 1
            assert client.get("/api/profile/habits").json()["games"] == 1
            for endpoint in ("/api/profile", "/api/history", "/api/puzzles/daily"):
                assert data["items"][0]["reason"] not in client.get(endpoint).text
            assert client.get("/api/history/review-mistakes/export").status_code == 404


def test_eligibility(tmp_path: Path) -> None:
    for seats, remote in [(["human"]*4, []), (["human"]*4, [1]), (["random"]*4, [])]:
        room = Room(Config(seats=seats, remote=remote, seed=13), "AABBCCDD", 77)
        habits.record(tmp_path, "a"*64, room, "seat", {}, [opening(room)])
        assert not (tmp_path / mistakes.FILE).exists()


def owner(client: TestClient) -> str:
    response = client.get(URL)
    assert "no-store" in response.headers["cache-control"]
    return habits._digest(client.cookies[habits.COOKIE])


def test_private_lifetime_and_damage(tmp_path: Path) -> None:
    p = opening(solo())
    app = create_app(games=tmp_path)
    with TestClient(app) as first, TestClient(app) as second:
        path = tmp_path / mistakes.FILE
        path.write_bytes(b"{")
        a, b = owner(first), owner(second)
        mistakes.add(tmp_path, a, [p, p])
        mistakes.add(tmp_path, b, [p])
        mixed = json.loads(path.read_bytes())
        mixed["0"*32] = {"owner": a, "position": {}}
        path.write_text(json.dumps(mixed))
        menu = first.get(URL).json()
        assert menu["due"] == 2 and second.get(URL).json()["due"] == 1
        key = URL + "/" + menu["items"][0]["id"]
        assert second.get(key).status_code == second.delete(key).status_code == 404
        assert second.post(key + "/answer", json={"action": p.better}).status_code == 404
        assert first.delete(key).status_code == 200
        assert first.get(URL).json()["due"] == 1
        first.delete("/api/profile/habits")
        assert first.get(URL).json()["items"] == [] and a not in path.read_text()
        assert second.get(URL).json()["due"] == 1
        second.delete("/api/profile/habits")
        assert not path.exists()


def test_schedule_and_progress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = opening(solo())
    day = DAY
    monkeypatch.setattr(puzzle_api, "today", lambda: day)
    with TestClient(create_app(games=tmp_path)) as client:
        mistakes.add(tmp_path, owner(client), [p])
        key = URL + "/" + client.get(URL).json()["items"][0]["id"]
        question = client.get(key)
        assert "no-store" in question.headers["cache-control"]
        assert "Practice marker" not in question.text and "chances" not in question.text
        assert [a["id"] for a in question.json()["frame"]["actions"]] == p.legal
        url = key + "/answer"
        for action in (-1, True, str(p.better)):
            assert client.post(url, json={"action": action}).status_code == 422
        for move, wait in [(p.better, 3), (p.played, 1), (p.better, 3), (p.better, 10), (p.better, 0)]:
            assert client.get(URL).json()["due"] == 1
            result = client.post(url, json={"action": move}).json()
            assert result["chances"] == [.21, .37] and result["explanation"] == p.reason
            assert result["correct"] == (move == p.better)
            assert client.post(url, json={"action": p.better}).status_code == 409
            day += timedelta(days=wait)
            assert result["due"] == (day.isoformat() if wait else None)
        assert client.get(URL).json()["due"] == 0
        assert not (tmp_path / "puzzle-progress.json").exists()


@pytest.mark.parametrize(("scores", "expected"), [
    (None, None), ([[.2, .5]], False), ([[.5, .2]], True), ([[.2, .23]], True),
    ([[.4, 1.], [.4, 0.]], True),
])
def test_new_choice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                    scores: list | None, expected: bool | None) -> None:
    p = opening(solo())
    choice = p.legal[2]
    monkeypatch.setattr(coach, "advisor", lambda *args: SimpleNamespace(
        kind="neural" if scores else "heuristic"))

    def paired(policy, view, moves, rng, count):
        assert view == p.view and moves == [choice, p.better] and count == 20
        assert scores is not None
        return np.tile(scores, (count // len(scores), 1))

    monkeypatch.setattr(coach, "paired", paired)
    with TestClient(create_app(games=tmp_path)) as client:
        mistakes.add(tmp_path, owner(client), [p])
        key = client.get(URL).json()["items"][0]["id"]
        data = client.post(f"{URL}/{key}/answer", json={"action": choice}).json()
        assert data["correct"] is expected and data["chances"] == [.21, .37]
        if scores:
            assert data["fresh"] == pytest.approx(np.mean(scores, axis=0))
        else:
            assert data["fresh"] is None
        assert client.get(URL).json()["due"] == int(expected is None)


def test_prune_finished_first_per_owner(tmp_path: Path) -> None:
    p = opening(solo())
    a, b = "a"*64, "b"*64
    mistakes.add(tmp_path, a, [p]*60)
    mistakes.add(tmp_path, b, [p])
    records = mistakes._read(tmp_path)
    keys = list(records)
    for i in (9, 12):
        records[keys[i]].due = None
        records[keys[i]].right = 3
    mistakes._write(tmp_path, records)
    mistakes.add(tmp_path, a, [p])
    assert set(keys) - mistakes._read(tmp_path).keys() == {keys[9]}
    mistakes.add(tmp_path, a, [p, p])
    records = mistakes._read(tmp_path)
    assert len(records) == 61 and set(keys) - records.keys() == {keys[0], keys[9], keys[12]}
