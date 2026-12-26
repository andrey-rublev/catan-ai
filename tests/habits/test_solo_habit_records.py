"""Exercise the private review boundary without simulating a game or loading a model."""
from collections.abc import Iterator
from datetime import datetime, timezone
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from catan.engine import Phase
from catan.server import game_review, habits, history
from catan.server.app import create_app
from catan.server.room import Config, Room


URL = "/api/profile/habits"


def game(*losses: float) -> habits.Review:
    return habits.Review(owner="a" * 64, date=datetime.now(timezone.utc), level="Easy",
                         compared=20, matched=7, items=[
                             habits.Lesson(kind="road", loss=x) for x in losses if x
                         ])


def test_distinct_games_denominator_window_and_order() -> None:
    repeated = game(.1, .1, .1)
    assert habits.summary([repeated, repeated, game()]) == {"games": 3, "rows": []}
    both = game(.1)
    both.items.append(habits.Lesson(kind="city", loss=.2))
    data = habits.summary([repeated] + [both] * 3 + [game()] * 17)
    assert data["games"] == 20
    assert [r["kind"] for r in data["rows"]] == ["city", "road"]
    assert [r["points"] for r in data["rows"]] == pytest.approx([3, 1.5])
    assert all(r["games"] == 3 for r in data["rows"])
    assert habits.summary([repeated] * 3)["rows"][0]["points"] == pytest.approx(30)
    assert habits.summary([both] * 3 + [game()] * 18)["rows"] == []


@pytest.mark.parametrize(("values", "trend"), [
    ([.4, .1] * 5 + [.1, .3] * 5, "unclear"),
    ([.2] * 20, "unclear"),
    ([.4] * 3 + [.1] * 2, "unclear"),
    ([.3, .29] * 5 + [.1, .09] * 5, "better"),
    ([.1] * 3 + [.9] + [.3] * 3, "worse"),
    ([0] * 10 + [.1] * 10, "worse"),
])
def test_trends(values: list[float], trend: str) -> None:
    assert habits.summary([game(v) for v in values])["rows"][0]["trend"] == trend


def test_categories() -> None:
    assert habits.kind("SETUP_ROAD", "BUILD_ROAD") == "opening"
    assert habits.kind("SETUP_SETTLEMENT", "BUILD_SETTLEMENT") == "opening"
    assert habits.kind("PRE_ROLL", "ROLL") == "card"
    for moves, expected in [
        (["BUILD_ROAD"], "road"), (["BUILD_CITY"], "city"),
        (["BUILD_SETTLEMENT"], "settlement"), (["TRADE"], "bank_trade"),
        (["MOVE_ROBBER"], "robber"), (["DISCARD"], "discard"),
        (["END_TURN"], "end_turn"), (["PLAY_KNIGHT", "BUY_DEV"], "card"),
        (["OFFER", "CONFIRM", "ACCEPT", "CANCEL", "DECLINE"], "player_trade"),
    ]:
        assert all(habits.kind("MAIN", move) == expected for move in moves)


def test_private_review_lifetime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    saves = tmp_path / "saves"
    saves.mkdir()
    solo = Room(Config(seats=["human", "random", "heuristic", "random"], seed=12345),
                "ABCDEF01", 44)
    solo.save(saves)
    token = next(iter(solo.tokens))
    for n, remote in enumerate([[], [1]], 2):
        room = Room(Config(seats=["human", "human"], remote=remote, seed=12345),
                    f"ABCDEF0{n}", 55)
        room.tokens = {"host": 0, "other": 1}
        room.save(saves)

    load = Room.load

    def finished(path: Path) -> Room:
        room = load(path)
        room.game.state.phase = Phase.OVER
        return room

    monkeypatch.setattr(Room, "load", staticmethod(finished))

    def review(room: Room, seat: int) -> Iterator[dict]:
        yield dict(status="done", compared=17, matched=9, items=[
            dict(kind="bank_trade", gap=.1283, index=99, reason="private marker",
                 moves=[{"label": "hidden cards"}])])

    monkeypatch.setattr(game_review, "review", review)
    final = history.Step(turn=30, current_player=0, phase="OVER", owners=[-1]*54,
                         buildings=[0]*54, roads=[-1]*72, robber=0, visible_vp=[10, 5],
                         dice_roll=5, event="ended the turn")
    replay = history.Replay(date="2026-01-01T00:00:00Z", seed=42, separate_red=True,
                            player_trades=True, seats=["human", "random"], colors=list(range(4)),
                            scores=[10, 5], winner=0,
                            steps=[final.model_copy(update={"phase": "MAIN"}), final])
    replay.save(tmp_path, solo.code)
    private = tmp_path / habits.FILE
    cookie = None
    for _ in range(2):  # clear the in-memory review cache via a server restart
        with TestClient(create_app(saves, games=tmp_path)) as client:
            if cookie:
                client.cookies.set(habits.COOKIE, cookie, domain="testserver.local", path="/api")
            client.get(URL)
            cookie = client.cookies[habits.COOKIE]
            for code, key in [(solo.code, token), (solo.code, token),
                              ("ABCDEF02", "host"), ("ABCDEF03", "host")]:
                with client.websocket_connect(f"/api/games/{code}/review") as ws:
                    ws.send_text(key)
                    assert ws.receive_json()["status"] == "done"
            assert client.get(URL).json() == {"games": 1, "rows": []}
            raw = private.read_text()
            records = json.loads(raw)
            assert len(records) == 1
            row = next(iter(records.values()))
            assert set(row) == {"owner", "date", "level", "matched", "compared", "items"}
            assert row["level"] == "Medium" and row["compared"] == 17 and row["matched"] == 9
            assert row["items"] == [{"kind": "bank_trade", "loss": .1283}]
            assert all(x not in raw for x in [token, cookie, solo.code, "hidden", "private marker"])
            with TestClient(create_app(saves, games=tmp_path)) as other:
                with other.websocket_connect(f"/api/games/{solo.code}/review") as ws:
                    ws.send_text("other")
                    assert ws.receive()["code"] == 4403
                with other.websocket_connect("/api/games/ABCDEF03") as ws:
                    ws.send_json({"token": "other"})
                    assert "habits" not in ws.receive_json()
                assert other.get(URL).json() == {"games": 0, "rows": []}
                assert other.delete(URL).status_code == 200
                assert private.read_text() == raw
                for url in ("/api/profile", "/api/history", f"/api/history/{solo.code}",
                            f"/api/history/{solo.code}/export"):
                    response = other.get(url)
                    assert response.status_code == 200
                    assert all(x not in response.text for x in
                               ["private marker", "bank_trade", "habits", token, cookie, "0.1283"])
                assert other.get(f"/api/history/{solo.code}/export").json() == replay.model_dump(mode="json")
                assert other.get("/api/history/review-habits/export").status_code == 404
    with TestClient(create_app(games=tmp_path)) as client:
        client.cookies.set(habits.COOKIE, cookie, domain="testserver.local", path="/api")
        assert client.get(URL).json()["games"] == 1
        assert client.delete(URL).status_code == 200
        assert not private.exists()
        assert client.get(URL).json()["games"] == 0
        assert client.get("/api/profile").json()["games"] == 1


def test_damaged_habits(tmp_path: Path) -> None:
    with TestClient(create_app(games=tmp_path)) as client:
        for bad in (b"{", b"\xff", b'{"wrong": {"items": [null]}}'):
            (tmp_path / habits.FILE).write_bytes(bad)
            assert client.get("/api/profile").json()["rating"] == 1000
            assert client.get(URL).json() == {"games": 0, "rows": []}
        valid = game(.2)
        valid.owner = habits._digest(client.cookies[habits.COOKIE])
        mixed = {"a" * 64: valid.model_dump(mode="json"), "b" * 64: {"items": [None]}}
        (tmp_path / habits.FILE).write_text(json.dumps(mixed))
        assert client.get(URL).json()["games"] == 1


def test_habits_are_private_even_when_both_browsers_have_reviews(tmp_path: Path) -> None:
    with TestClient(create_app(games=tmp_path)) as first, TestClient(create_app(games=tmp_path)) as second:
        for client in (first, second):
            response = client.post("/api/games", json={"seats": ["human", "random"]})
            assert "HttpOnly" in response.headers["set-cookie"]
        a, b = (habits._digest(c.cookies[habits.COOKIE]) for c in (first, second))
        path = tmp_path / habits.FILE
        records = {f"{i:064x}": game(.15 if i % 2 else .08) for i in range(48)}
        for i, row in enumerate(records.values()):
            row.owner = a if i % 2 else b
        habits._write(path, records)
        for client, points in [(first, 15), (second, 8)]:
            result = client.get(URL)
            assert "no-store" in result.headers["cache-control"]
            assert result.json() == {"games": 20, "rows": [
                {"kind": "road", "games": 20, "points": points, "trend": "unclear"}]}
        first.delete(URL)
        assert first.get(URL).json()["games"] == 0
        assert second.get(URL).json()["games"] == 20
        assert len(habits._read(path)) == 24 and a not in path.read_text()

