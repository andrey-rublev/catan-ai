from pathlib import Path

from fastapi.testclient import TestClient

from catan.server.app import create_app
from catan.server.history import Replay, Step


def test_profile(tmp_path: Path) -> None:
    def result(day: int, seats: list[str], scores: list[int], winner: int | None) -> Replay:
        final = Step(turn=30, current_player=0, phase="OVER", owners=[-1]*54,
                     buildings=[0]*54, roads=[-1]*72, robber=0, visible_vp=scores,
                     dice_roll=5, event="ended the turn")
        return Replay(date=f"2026-01-{day:02d}T00:00:00Z", seed=42, separate_red=True,
                      player_trades=True, seats=seats, colors=list(range(4)), scores=scores,
                      winner=winner, steps=[final.model_copy(update={"phase": "MAIN"}), final])

    with TestClient(create_app(games=tmp_path)) as client:
        initial = client.get("/api/profile").json()
        assert initial["games"] == 0 and initial["rating"] == 1000
        (tmp_path / "DEADBEEF.json").write_text("invalid")
        games = [
            result(4, ["human", "random"], [10, 5], 0),
            result(1, ["random", "human"], [10, 6], 0),
            result(3, ["human", "random", "neural", "road"], [10, 4, 6, 7], 0),
            result(2, ["city", "human"], [7, 10], 1),
            result(5, ["human", "neural"], [8, 10], 1),
            result(6, ["human", "human"], [10, 5], 0),
            result(7, ["random", "road"], [10, 5], 0),
            result(8, ["human", "heuristic"], [4, 10], 1),
            result(9, ["human", "heuristic"], [8, 8], None),
            result(10, ["human", "neural", "expert", "random"], [10, 7, 9, 2], 0),
        ]
        for game in games + [games[0]]:
            assert client.post("/api/history/import", json=game.model_dump()).status_code == 200
        assert client.get("/api/profile").json() == {
            "games": 8, "wins": 4, "average_vp": 8.25, "longest_win_streak": 3,
            "rating": 1000 - 24 + 16 + 24 + 8 - 8 - 16 + 28,
            "difficulties": {
                "Easy": {"games": 2, "wins": 1, "win_rate": 50},
                "Medium": {"games": 3, "wins": 1, "win_rate": 33.3},
                "Hard": {"games": 2, "wins": 1, "win_rate": 50},
                "Expert": {"games": 1, "wins": 1, "win_rate": 100},
            },
        }


def test_speed_control(tmp_path: Path) -> None:
    with TestClient(create_app(tmp_path)) as client:
        game = client.post("/api/games", json={"seats": ["human", "human", "random"],
                                                "remote": [1]}).json()
        code = game["id"]
        join = client.post("/api/join", json={"code": code + "-" + next(iter(game["invites"]))})
        with client.websocket_connect("/api/games/" + code) as ws:
            ws.send_json({"token": next(iter(game["tokens"]))})
            assert ws.receive_json()["rev"] == 0
            ws.send_json({"delay_ms": 150})
            frame = ws.receive_json()
            assert frame["delay_ms"] == 150 and frame["rev"] == 0
            ws.send_json({"delay_ms": -1})
            assert "error" in ws.receive_json()
        with client.websocket_connect("/api/games/" + code) as ws:
            ws.send_json({"token": next(iter(join.json()["tokens"]))})
            assert ws.receive_json()["delay_ms"] == 150
            ws.send_json({"delay_ms": 2000})
            assert "error" in ws.receive_json()
