import json
from pathlib import Path
from random import Random
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from importlib import import_module

from fastapi.testclient import TestClient
import pytest

from catan.engine import Game
from catan.server.app import create_app
from catan.server.coach import advisor, suggest
from catan.server.history import Replay, analyze, capture
from catan.server.policies import Policy
from catan.server.room import Config, Room


@pytest.mark.parametrize("count", [2, 3, 4])
def test_public_legal(count: int) -> None:
    game = Game.new(count, seed=42, player_trades=True)
    policy = advisor(count, True)
    rng = Random(19)
    for _ in range(30):
        view = game.state.public_view(game.current_player)
        legal = game.legal_actions()
        answer = suggest(view, legal, policy)
        candidates = answer["candidates"]
        assert len(set(c["id"] for c in candidates)) == min(len(legal), 3)
        assert all(c["id"] in legal and c["reason"] for c in candidates)
        if policy.kind == "neural":
            assert all(0 <= c["chance"] <= 1 for c in candidates)
            assert candidates[0]["id"] == policy_choice(policy, game)
        # Reassign hidden hands and randomness. Only the active snapshot
        # and menu can enter the coach, so its entire response is invariant.
        other = game.clone()
        rng.shuffle(other.state.dev_deck)
        other.state.rng = Random(87)
        for hand in other.state.resources:
            if hand is not other.state.resources[game.current_player]:
                rng.shuffle(hand)
        assert other.state.public_view(game.current_player) == view
        assert suggest(other.state.public_view(game.current_player), other.legal_actions(), policy) == answer
        game.step(candidates[0]["id"])


def policy_choice(policy: Policy, game: Game) -> int:
    moves = game.legal_actions()
    if game.state.pending_offer is None and game.state.turn <= 3 * game.state.num_players:
        moves = [m for m in moves if m < 330]
    return policy.bot.act(game, moves)


def test_replay_round_trip(tmp_path: Path) -> None:
    room = Room(Config(seed=1729, seats=["army", "port", "road", "city"]), "A1234567", 42)
    original = []
    while not room.game.is_over:
        original.append(room.message(None))
        room.advance(room.policies[room.game.current_player].choose(room.game))
    original.append(room.message(None))
    game, decisions = capture(room)
    analyze(game, decisions, tmp_path, room.code, None)
    raw = (tmp_path / "A1234567.json").read_bytes()
    assert Replay.model_validate_json(raw) == game
    assert len(original) == len(game.steps)
    for expected, step in zip(original, game.steps):
        for field in ("owners", "roads", "buildings", "robber", "visible_vp", "turn", "phase"):
            value = expected[field]
            assert getattr(step, field) == (list(value) if isinstance(value, tuple) else value)
        if expected["rev"]:
            assert step.event == expected["log"][-1][1]
    assert game.steps[0].coach
    assert game.scores == original[-1]["scores"]
    if advisor(4, True).kind == "neural":
        assert all(len(s.chances) == 4 for s in game.steps[:-1])
    for key in ("entropy", "tokens", "dev_cards", "resources", "dev_deck", "moves", "invites"):
        assert f'"{key}":'.encode() not in raw
    with TestClient(create_app(games=tmp_path)) as client:
        assert client.get("/api/history").json()[0]["id"] == room.code
        saved = client.get("/api/history/A1234567/export").json()
        response = client.post("/api/history/import", json=saved)
        assert response.status_code == 200
        code = response.json()["id"]
        assert code != room.code
        assert client.get(f"/api/history/{code}/export").json() == json.loads(raw)
        assert client.get(f"/api/history/{code}").json()["board"]["numbers"]
        assert client.get("/api/history/unknown").status_code == 404
        assert client.post("/api/history/import", json={**saved, "tokens": {}}).status_code == 422
        saved["steps"][0]["robber"] = -1
        assert client.post("/api/history/import", json=saved).status_code == 422


def test_only_current_human_and_revision(tmp_path: Path) -> None:
    with TestClient(create_app(games=tmp_path)) as client:
        room = client.post("/api/games", json={"seats": ["human", "human"], "player_trades": False}).json()
        url = "/api/games/" + room["id"]
        first, second = room["tokens"]
        for token in (second, "bad"):
            assert client.post(url+"/coach", json={"token": token, "rev": 0}).status_code == 403
        with client.websocket_connect(url) as socket:
            socket.send_json({"token": first})
            state = socket.receive_json()
            assert state["offers_left"] == 0
            answer = client.post(url+"/coach", json={"token": first, "rev": 0}).json()
            choice = answer["candidates"][0]["id"]
            assert choice in {a["id"] for a in state["actions"]}
            socket.send_json({"rev": 0, "action": choice})
            assert socket.receive_json()["rev"] == 1
            assert client.post(url+"/coach", json={"token": first, "rev": 0}).json()["stale"]
            assert client.get("/api/history").json() == []


def test_slow_coach_cannot_block_play(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    started, release = Event(), Event()

    def slow(*args) -> dict:
        started.set()
        assert release.wait(10)
        return {"candidates": []}

    monkeypatch.setattr(import_module("catan.server.app"), "suggest", slow)
    with TestClient(create_app(games=tmp_path)) as client, ThreadPoolExecutor(1) as pool:
        game = client.post("/api/games", json={"seats": ["human", "human"]}).json()
        token = next(iter(game["tokens"]))
        url = "/api/games/" + game["id"]
        with client.websocket_connect(url) as socket:
            socket.send_json({"token": token})
            move = socket.receive_json()["actions"][0]["id"]
            future = pool.submit(client.post, url+"/coach", json={"token": token, "rev": 0})
            try:
                assert started.wait(5)
                socket.send_json({"action": move, "rev": 0})
                assert socket.receive_json()["rev"] == 1
            finally:
                release.set()
            assert future.result().json() == {"stale": True}


def test_finished_game_is_archived(tmp_path: Path) -> None:
    with TestClient(create_app(games=tmp_path)) as client:
        game = client.post("/api/games", json={"seats": ["raider", "road"], "seed": 5,
                                              "delay_ms": 0}).json()
        with client.websocket_connect("/api/games/" + game["id"]) as socket:
            socket.send_json({"token": next(iter(game["tokens"]))})
            assert socket.receive_json()["seats"] == ["raider", "road"]
            socket.send_json({"control": "play"})
            while "scores" not in (state := socket.receive_json()):
                pass
            replay = client.get("/api/history/" + game["id"]).json()
            assert replay["scores"] == state["scores"]
            assert len(replay["steps"]) == state["rev"] + 1
