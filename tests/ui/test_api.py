import random
from pathlib import Path

from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect

from catan.engine import Game
from catan.server.app import create_app
from catan.server.views import snapshot
from catan.server.views import PRIVATE


def start(client: TestClient, seats: list[str], **options) -> dict:
    response = client.post("/api/games", json=dict(seats=seats, delay_ms=0, seed=42, **options))
    assert response.status_code == 200
    return response.json()


def auth(socket, game: dict) -> dict:
    socket.send_json({"token": next(iter(game["tokens"]))})
    return socket.receive_json()


def test_full_game() -> None:
    rng = random.Random(10)
    with TestClient(create_app()) as client:
        game = start(client, ["human", "heuristic", "random"])
        with client.websocket_connect("/api/games/" + game["id"]) as socket:
            state = auth(socket, game)
            while state["phase"] != "OVER":
                assert state["player"] == 0
                assert sum(state["resources"]) == state["resource_counts"][0]
                assert sum(state["dev_cards"]) == state["dev_counts"][0]
                assert not {"rng", "dev_deck", "seed", "scores", "tokens"} & state.keys()
                if state["forced"]:  # The room declines a trade that this seat can't pay for.
                    assert [a["kind"] for a in state["actions"]] == ["DECLINE"]
                elif state["current_player"] == 0:
                    action = rng.choice(state["actions"])
                    assert action["label"]
                    socket.send_json({"action": action["id"], "rev": state["rev"]})
                else:
                    assert state["actions"] == []
                next_state = socket.receive_json()
                assert next_state["rev"] == state["rev"] + 1
                state = next_state
            assert state["turn"] > 0 and state["actions"] == []
            assert state["winner"] is None or state["scores"][state["winner"]] >= 10


def test_private_seats_and_reconnect(tmp_path: Path) -> None:
    with TestClient(create_app(tmp_path)) as client:
        game = start(client, ["human", "human"], remote=[1])
        url = "/api/games/" + game["id"]
        code = game["id"] + "-" + next(iter(game["invites"]))
        guest = client.post("/api/join", json={"code": code}).json()
        assert client.post("/api/join", json={"code": code}).status_code == 404
        with client.websocket_connect(url) as bad, pytest.raises(WebSocketDisconnect):
            bad.send_json({"token": game["id"]})
            bad.receive_json()
        with client.websocket_connect(url) as a, client.websocket_connect(url) as b:
            host, other = auth(a, game), auth(b, guest)
            b.send_json({"action": host["actions"][0]["id"], "rev": 0})
            assert "error" in b.receive_json()
            for rev in range(8):
                actor = host["current_player"]
                assert (host, other)[1-actor]["actions"] == []
                move = (host, other)[actor]["actions"][0]
                (a, b)[actor].send_json({"action": move["id"], "rev": rev})
                host, other = a.receive_json(), b.receive_json()
                assert host["player"] == 0 and other["player"] == 1
                assert host["resource_counts"] == [sum(host["resources"]), sum(other["resources"])]
                assert host["log"] == other["log"]
            assert host["resources"] != other["resources"]
            a.send_json({"action": 0, "rev": 0})
            assert "error" in a.receive_json()
        with client.websocket_connect(url) as again:
            assert auth(again, game) == host
    with TestClient(create_app(tmp_path)) as restarted, restarted.websocket_connect(url) as socket:
        assert auth(socket, guest) == other


def test_watch_and_fallback() -> None:
    with TestClient(create_app()) as client:
        game = start(client, ["neural", "random", "random", "heuristic"], checkpoint="missing.pt")
        with client.websocket_connect("/api/games/" + game["id"]) as socket:
            state = auth(socket, game)
            assert state["seats"][0] == "heuristic"
            assert state["paused"] and state["player"] is None
            assert not set(PRIVATE).intersection(state)
            socket.send_json({"control": "step"})
            frame = socket.receive_json()
            assert frame["rev"] == 1 and not frame["actions"]
            socket.send_json({"delay_ms": 5000})
            assert socket.receive_json()["delay_ms"] == 5000
            for control in ("play", "pause"):
                socket.send_json({"control": control})
                assert socket.receive_json()["paused"] == (control == "pause")


def test_opponent_card_types_and_hidden_scores_never_change_payload() -> None:
    game = Game.new(3, seed=12)
    state = game.state
    state.resources[1][0] = 2
    state.resources[2][2] = 2
    state.dev_cards[1][0] = 1
    state.dev_cards[2][4] = 1
    before = snapshot(game, 0)
    state.resources[1], state.resources[2] = state.resources[2], state.resources[1]
    state.dev_cards[1], state.dev_cards[2] = state.dev_cards[2], state.dev_cards[1]
    assert snapshot(game, 0) == before
    assert snapshot(game, 1)["resources"] == (0, 0, 2, 0, 0)
    assert snapshot(game, 1)["my_vp"] == 1
