from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from fastapi.testclient import TestClient
import numpy as np
import pytest

from catan.bots import HeuristicBot
from catan.engine import ACTION_SPACE_SIZE, Game
from catan.rl.encode import INPUT_SIZE, VERTICES
from catan.rl.portable import PORTABLE, SOURCE, PortableBot, export
from catan.rl.trading import room_moves
from catan.server import policies
from catan.server.app import DIST, create_app
from catan.server.coach import advisor
from catan.server.room import Config, Room


@pytest.mark.skipif(not SOURCE.is_file(), reason="Install the default Hard checkpoint first")
def test_serving_parity(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from catan.rl.serving import load_bot

    dest = tmp_path / PORTABLE
    export(SOURCE, dest)
    manifest = json.loads(dest.with_suffix(".json").read_text())
    assert manifest["source_sha256"] == sha256(SOURCE.read_bytes()).hexdigest()
    reference, portable = load_bot(SOURCE), PortableBot(dest)
    assert portable.model.search == reference.model.search
    rival = HeuristicBot()
    timings = []
    for i in range(6):
        game = Game.new(seed=1729 + i, player_trades=True)
        while not game.is_over:
            moves = room_moves(game)
            if len(moves) == 1:
                action = moves[0]
            elif game.current_player == i % 4:
                start = perf_counter()
                action = portable.act(game, moves)
                timings.append(1000 * (perf_counter() - start))
                assert action == reference.act(game, moves)
            else:
                action = rival.act(game, moves)
            game.step(action)
    assert len(timings) >= 300
    p95 = np.percentile(timings, 95)
    print(f"{len(timings)} matching decisions, portable p95 {p95:.2f} ms")
    # Wall-clock benchmarks need an idle host, especially during parallel training.
    if os.getenv("TIDEHOLD_BENCHMARK") == "1":
        assert p95 < 50


def tiny_model(path: Path) -> None:
    # A real NumPy policy for installations without torch or trained artifacts.
    path.parent.mkdir(parents=True)
    weights = {"site.weight": np.zeros((2, VERTICES[1]), np.float32)}
    for name, size, inputs in (("first", 4, INPUT_SIZE), ("second", 4, 4),
                               ("policy", ACTION_SPACE_SIZE, 4), ("value", 1, 4)):
        weights[name + ".weight"] = np.zeros((size, inputs), np.float32)
        weights[name + ".bias"] = np.zeros(size, np.float32)
    np.savez(path, **weights)
    path.with_suffix(".json").write_text(json.dumps(dict(
        version=1, weights_sha256=sha256(path.read_bytes()).hexdigest(), search={"draft": True})))


def test_fallback_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(policies, "CHECKPOINTS", tmp_path)
    path = tmp_path / PORTABLE
    tiny_model(path)
    pt = path.with_name("best.pt")
    pt.touch()
    config = Config(seats=["neural", "human", "random", "heuristic"], seed=7)
    with monkeypatch.context() as patch:
        from types import SimpleNamespace
        patch.setitem(sys.modules, "catan.rl.agent", SimpleNamespace(NeuralBot=lambda *a, **k: object()))
        assert Room(config, "TEST", 8).message(1)["backends"][0] == "torch"

    monkeypatch.delitem(sys.modules, "catan.rl.agent", raising=False)
    monkeypatch.setitem(sys.modules, "torch", None)
    room = Room(config, "TEST", 8)
    assert room.message(1)["backends"][0] == "portable"
    assert room.message(1)["search"][0]
    assert room.policies[0].choose(room.game) in room.game.legal_actions()
    assert room.policies[0].backend == "portable"
    pt.unlink()
    assert advisor(4, True).backend == "portable"
    assert policies.Policy("neural", None).backend == "portable"
    path.write_bytes(b"broken")
    state = Room(config, "TEST", 8).message(1)
    assert state["seats"][0] == "heuristic" and state["backends"][0] is None
    path.unlink()
    assert policies.Policy("neural", None).kind == "heuristic"


def test_install_files(monkeypatch: pytest.MonkeyPatch) -> None:
    if not (DIST / "sw.js").exists():
        monkeypatch.setattr(sys.modules["catan.server.app"], "DIST", DIST.parent / "public")
    with TestClient(create_app()) as client:
        manifest = client.get("/manifest.webmanifest")
        assert manifest.headers["content-type"] == "application/manifest+json"
        assert manifest.json()["start_url"] == "/"
        for icon in manifest.json()["icons"]:
            assert client.get(icon["src"]).headers["content-type"] == "image/svg+xml"
        worker = client.get("/sw.js")
        assert worker.headers["content-type"].startswith("text/javascript")
        assert worker.headers["cache-control"] == "no-cache"
        assert client.get("/offline.html").status_code == 200


def test_dry_run() -> None:
    data = subprocess.check_output([sys.executable, "packaging/build.py", "--dry-run"])
    plan = json.loads(data)
    files = set(plan["files"])
    assert plan["entry"] == "packaging/launch.py"
    assert "torch" in plan["exclude"]
    assert {f for f in files if not f.startswith("web/dist/")} == {
        f"checkpoints/{PORTABLE.as_posix()}", f"checkpoints/{PORTABLE.with_suffix('.json').as_posix()}"}
    assert not any(p.endswith(".pt") or "node_modules" in p for p in files)
    for name in ("index.html", "sw.js", "offline.html", "manifest.webmanifest", "island.svg"):
        assert f"web/dist/{name}" in files
    if (DIST / "assets").exists():
        assert any(p.startswith("web/dist/assets/") and p.endswith(".js") for p in files)
