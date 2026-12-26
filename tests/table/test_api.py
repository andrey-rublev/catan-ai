"""Table mode over HTTP and its sockets, with a fake recogniser."""
import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import pytest

from catan.engine import Board
from catan.server import table_api as api
from catan.table.speech import Scripted
from catan.table.tracker import Island


@pytest.fixture
def web(tmp_path):
    ears: list = []
    app = FastAPI()
    app.include_router(api.routes(tmp_path / "table", tmp_path, lambda: ears[0]))
    with TestClient(app) as client:
        yield client, ears, tmp_path / "table"


def start(client) -> tuple[str, dict, dict]:
    body = dict(island=Island.of(Board.generate(1)).model_dump(), players=["Alex", "Sam", "Priya", "Jo"], me=0,
                colors=["red", "blue", "white", "orange"])
    made = client.post("/api/table", json={"start": body}).json()
    return f"/api/table/{made['id']}", {"x-table": made["token"]}, made


def setup_done(client, url: str, key: dict) -> dict:
    shot = client.get(url, headers=key).json()
    while shot["phase"].startswith("SETUP"):
        kind = "settlement" if shot["phase"] == "SETUP_SETTLEMENT" else "road"
        shot = client.post(url + "/enter", headers=key, json={"event": {"kind": kind, "site": shot["sites"][kind][0]}}).json()
    return shot


def test_a_game_by_hand_with_undo_and_correction(web):
    client, _, folder = web
    url, key, made = start(client)
    shot = setup_done(client, url, key)
    assert shot["entries"] == 16
    shot = client.post(url + "/enter", headers=key, json={"event": {"kind": "roll", "total": 6}}).json()
    assert shot["dice_roll"] == 6
    shot = client.post(url + "/correct", headers=key, json={"index": 16, "event": {"kind": "roll", "seat": 0, "total": 9}}).json()
    assert shot["dice_roll"] == 9 and shot["review"] == []
    shot = client.post(url + "/undo", headers=key).json()
    assert shot["phase"] == "PRE_ROLL" and shot["can_redo"]
    assert client.post(url + "/redo", headers=key).json()["dice_roll"] == 9
    saved = json.loads(next(folder.glob("*.json")).read_text())
    assert len(saved["log"]) == 17


def test_the_rules_answer_with_what_is_missing(web):
    client, _, _ = web
    url, key, _ = start(client)
    answer = client.post(url + "/enter", headers=key, json={"event": {"kind": "settlement"}})
    assert answer.json()["refused"]["field"] == "site"
    assert client.post(url + "/answer", headers=key, json={"id": 5, "yes": True}).status_code == 410


def test_tokens_and_other_sites(web):
    client, _, _ = web
    url, key, _ = start(client)
    assert client.get(url).status_code == 404
    assert client.get(url, headers={"x-table": "wrong"}).status_code == 404
    assert client.get(url, headers={**key, "origin": "https://evil.example"}).status_code == 403
    with client.websocket_connect(url + "/live") as socket:
        socket.send_text(json.dumps({"role": "camera", "token": "wrong"}))
        assert socket.receive()["type"] == "websocket.close"


def test_talk_reaches_the_log_and_words_stay_off_the_disk(web):
    client, ears, folder = web
    url, key, made = start(client)
    setup_done(client, url, key)
    ears.append(Scripted(["okay that's a nine"]))
    client.post(url + "/mode", headers=key, json={"auto": True, "agreed": True})
    rng = np.random.default_rng(0)
    sound = np.concatenate([rng.normal(0, .002, 8000), rng.normal(0, .2, 12000), rng.normal(0, .002, 16000)])
    with client.websocket_connect(url + "/live") as screen, client.websocket_connect(url + "/live") as mic:
        screen.send_text(json.dumps({"role": "screen", "token": made["token"]}))
        assert screen.receive_json()["live"]["voice"] is False
        mic.send_text(json.dumps({"role": "voice", "token": made["token"]}))
        assert mic.receive_json()["ready"] == "scripted"
        while not screen.receive_json()["live"]["voice"]:
            pass
        mic.send_bytes((sound * 32767).astype("<i2").tobytes())
        assert mic.receive_json()["text"] == "okay that's a nine"
    shot = client.get(url, headers=key).json()
    assert shot["dice_roll"] == 9 and shot["log"][-1]["source"] == "voice" and not shot["live"]["voice"]
    assert "nine" not in next(folder.glob("*.json")).read_text()
    assert not (folder / "media").exists()


def test_recordings_are_kept_only_when_switched_on(web):
    client, ears, folder = web
    url, key, made = start(client)
    setup_done(client, url, key)
    assert client.post(url + "/media", headers=key, json={"keep": True}).json()["keep_media"]
    ears.append(Scripted(["eight"]))
    client.post(url + "/mode", headers=key, json={"auto": True, "agreed": True})
    sound = np.concatenate([np.zeros(8000), np.random.default_rng(1).normal(0, .2, 9000), np.zeros(16000)])
    with client.websocket_connect(url + "/live") as mic:
        mic.send_text(json.dumps({"role": "voice", "token": made["token"]}))
        mic.receive_json()
        mic.send_bytes((sound * 32767).astype("<i2").tobytes())
        mic.receive_json()
    assert len(list((folder / "media").rglob("*.wav"))) == 1


def test_a_picture_of_nothing(web):
    client, _, _ = web
    assert client.post("/api/table/photo", content=b"no photo" * 50).status_code in (400, 503)


def test_a_bad_position_is_explained(web):
    client, _, _ = web
    island = Island.of(Board.generate(1)).model_dump()
    answer = client.post("/api/table", json={"start": dict(island=island, players=["A", "A"], me=0)})
    assert answer.status_code == 422 and "different name" in answer.text
