from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
import pytest

from catan.server import coach, openings
from catan.server.app import create_app

URL = "/api/puzzles/openings/"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(coach, "advisor", lambda *_: SimpleNamespace(kind="neural"))
    with TestClient(create_app(games=tmp_path)) as c:
        yield c
    assert not list(tmp_path.glob("puzzle*"))


def score(monkeypatch, values):
    """Give each site a fixed estimate instead of playing anything out."""
    monkeypatch.setattr(coach, "paired", lambda policy, v, moves, rng, samples:
                        np.tile([values.get(m, .1) for m in moves], (samples, 1)))


@pytest.mark.parametrize("placed", range(openings.SETTLEMENTS))
def test_the_id_alone_rebuilds_every_seat_of_the_draft(placed):
    first, puzzle = openings.position(f"77-{placed}")
    again, _ = openings.position(f"77-{placed}")
    assert puzzle["state"]["moves"] == openings.position(f"77-{placed}")[1]["state"]["moves"]
    assert first.legal_actions() == again.legal_actions()
    assert first.state.phase.name == "SETUP_SETTLEMENT"
    assert first.current_player == (0, 1, 2, 3, 3, 2, 1, 0)[placed]


def test_grading(client, monkeypatch):
    key = client.get(URL + "new").json()["id"]
    question = client.get(URL + key).json()
    legal = [m["id"] for m in question["frame"]["actions"]]
    best, near, poor = legal[3], legal[5], legal[9]
    score(monkeypatch, {best: .32, near: .29, poor: .2})
    results = {m: client.post(f"{URL}{key}/answer", json={"action": m}).json()
               for m in (best, near, poor, legal[0])}
    assert [r["best"] for r in results.values()] == [best] * 4
    # A gap of four points or less is never called a mistake.
    assert [r["correct"] for r in results.values()] == [True, True, False, False]
    assert all(str(m) in r["chances"] for m, r in results.items())
    assert "progress" not in results[best]
    after = results[poor]["after"]
    assert after["actions"] == [] and after["phase"] == "SETUP_ROAD"


@pytest.mark.parametrize("key", ["1-8", "01-2", "-1-2", "1", "1-", "x-1", "1000000000-1", "1-2-3", "²-1"])
def test_unknown_islands(client, key):
    assert client.get(URL + key).status_code == 404
    assert client.post(f"{URL}{key}/answer", json={"action": 1}).status_code == 404


def test_illegal_site(client):
    assert client.post(URL + "5-2/answer", json={"action": 0}).status_code == 422


def test_needs_hard(client, monkeypatch):
    monkeypatch.setattr(coach, "advisor", lambda *_: SimpleNamespace(kind="heuristic"))
    assert client.get(URL + "new").status_code == 503


def test_real_network_repeats_its_answer():
    policy = coach.advisor(4, False)
    if policy.kind != "neural":
        pytest.skip("needs a trained network")
    game, _ = openings.position("31-4")
    choice = game.legal_actions()[0]
    first = openings.grade(policy, "31-4", game, choice)
    assert first == openings.grade(policy, "31-4", game, choice)
    assert max(first["chances"], key=first["chances"].get) == first["best"]
    assert choice in first["chances"]
