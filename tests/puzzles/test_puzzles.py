from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from catan.engine import decode
from catan.server.app import create_app
from catan.server.puzzle_api import daily, pack, progress
from catan.server.puzzles import MARGIN, THEMES, build, lesson, load_game


def check(p: dict) -> None:
    game = load_game(p)
    legal = game.legal_actions()
    assert len(legal) > 1 and legal == p["legal"]
    assert p["best"] in legal
    assert set(map(int, p["chances"])) == set(legal)
    scores = sorted(p["chances"].values(), reverse=True)
    assert 1 >= scores[0] == p["chances"][str(p["best"])]
    assert scores[-1] >= 0
    assert scores[0] - scores[1] == pytest.approx(p["margin"])
    assert p["margin"] > MARGIN
    view = game.state.public_view(game.current_player)
    assert lesson(game, view, p["best"], legal) == (p["theme"], p["explanation"])
    if p["theme"] == "endgame":
        game.step(p["best"])
        assert game.winner == view.player
    if p["theme"] == "robber":
        assert decode(p["best"]).b >= 0


def test_generator() -> None:
    if not any(Path("checkpoints/v3a-combined", f).exists() for f in ("best.pt", "hard.npz")):
        pytest.skip("Requires the Hard checkpoint")
    batch = build(2, 7331)
    assert batch and batch == build(2, 7331)
    for p in batch:
        check(p)


def test_shipped_pack() -> None:
    counts = Counter()
    seen = set()
    for p in pack().values():
        check(p)
        counts[p["theme"]] += 1
        key = p["state"]["seed"], p["theme"]
        assert key not in seen
        seen.add(key)
    assert len(pack()) >= 150
    assert set(counts) == set(THEMES) and min(counts.values()) >= 15


def test_daily_variety() -> None:
    for offset in range(365):
        entries = daily(date(2027, 1, 1) + timedelta(days=offset))
        assert len({p["difficulty"] for p in entries}) == 5
        assert len({p["state"]["seed"] for p in entries}) == 5
        assert len({p["theme"] for p in entries}) == 5


def test_schedule_and_profile(tmp_path: Path) -> None:
    first = date(2026, 12, 21)
    assert daily(first) == daily(first)
    assert daily(first) != daily(first + timedelta(days=1))
    for offset, streak in [(0, 1), (1, 2), (3, 1)]:
        day = first + timedelta(days=offset)
        puzzles = daily(day)
        assert len(puzzles) == len({p["theme"] for p in puzzles}) == 5
        assert puzzles == sorted(puzzles, key=lambda p: p["difficulty"])
        for i, p in enumerate(puzzles):
            before = progress(tmp_path, day)
            after = progress(tmp_path, day, p, i != 0)
            assert (after["rating"] > before["rating"]) == (i != 0)
            assert progress(tmp_path, day, p, i == 0) == after
        assert progress(tmp_path, day)["streak"] == streak
    assert progress(tmp_path, day+timedelta(days=2))["streak"] == 0


def test_api(tmp_path: Path) -> None:
    with TestClient(create_app(games=tmp_path)) as client:
        api = "/api/puzzles/"
        assert client.get(api+"missing").status_code == 404
        themes = client.get(api+"themes").json()
        assert set(themes) == set(THEMES)
        ids = client.get(api+"daily").json()["ids"]
        assert len(ids) == 5
        for i, key in enumerate(ids):
            puzzle = pack()[key]
            item = client.get(api+key).json()
            assert "chances" not in item and "best" not in item and "state" not in item
            assert item["frame"]["resources"] == list(load_game(puzzle).state.public_view(
                item["frame"]["player"]).resources)
            path = api+key+"/answer"
            assert client.post(path, json={"action": -1}).status_code == 422
            move = puzzle["best"] if i else next(m for m in puzzle["legal"] if m != puzzle["best"])
            reply = client.post(path, json={"action": move}).json()
            assert reply["correct"] == bool(i)
            assert reply["after"]["actions"] == []
            for k in ("best", "chances", "explanation"):
                assert reply[k] == puzzle[k]
    with TestClient(create_app(games=tmp_path)) as client:
        stats = client.get("/api/profile").json()
        assert stats["puzzles"]["solved"] == 4
        assert stats["puzzles"]["streak"] == 1
        assert stats["games"] == 0 and stats["rating"] == 1000
