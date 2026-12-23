"""Release checks use only synthetic scores and unreserved smoke boards."""
import json
from pathlib import Path

import pytest

from catan.bots import HeuristicBot
from catan.engine import Game
from catan.rl import portable, release_gate as release
from catan.rl.trading import room_moves
from catan.rl.v8_protocol import freeze

V7 = Path("checkpoints/v7a-trader/best.pt")
SHA = "fced05d89fad4fc2b9dc09f720d78c9c475239ca86ca20e55da7acb0938b0081"
SEED = release.SMOKE + 20_000


def selection(path: Path, point: dict) -> dict:
    chosen = freeze(point, "a" * 64)
    summary = dict(selected=0, finalists=[chosen], confirmation={"passed": False}, smoke=False,
                   **{k: chosen[k] for k in ("sha256", "source_sha256", "code_sha256")})
    (path / "summary.json").write_text(json.dumps(summary))
    (path / "selected.json").write_text(json.dumps(chosen))
    return summary


def test_frozen_settings(tmp_path: Path) -> None:
    summary = selection(tmp_path, {"risk": -1})
    assert release._selection(tmp_path)["passed"] is False
    for change in (dict(smoke=True), dict(selected=True), dict(source_sha256=SHA),
                   dict(sha256=SHA), dict(confirmation={"passed": 0}), dict(code_sha256=SHA)):
        (tmp_path / "summary.json").write_text(json.dumps(summary | change))
        with pytest.raises(ValueError):
            release._selection(tmp_path)
    point = summary["finalists"][0]
    point["parameters"]["worlds"] = 6.0
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    (tmp_path / "selected.json").write_text(json.dumps(point))
    with pytest.raises(ValueError):
        release._selection(tmp_path)


@pytest.fixture
def trader() -> Path:
    pytest.importorskip("torch")
    if not V7.exists():
        pytest.skip("Requires v7a-trader")
    return V7


def test_release_base_games(trader: Path, tmp_path: Path) -> None:
    from catan.rl.agent import NeuralBot

    base = selection(tmp_path, {})["finalists"][0]
    player = release._prepare(trader, tmp_path / "base.pt", base)
    plain = NeuralBot(trader, trades=True)
    rival = HeuristicBot()
    for seat in range(2):
        game = Game.new(seed=SEED + seat, player_trades=True)
        composed = release._CachedTrader(player)
        while not game.is_over:
            moves = room_moves(game)
            if game.current_player == seat:
                action = plain.act(game, moves)
                assert composed.act(game, moves) == action
            else:
                action = rival.act(game, moves)
            game.step(action)


def test_release_promotion(trader: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    from catan.rl.agent import NeuralBot

    selection(tmp_path, {"margin": 1, "prior": -1})
    args = dict(name="check", candidate=trader, champion=trader, candidate_sha=SHA,
                champion_sha=SHA, seed=SEED, workers=1, root=tmp_path)
    for change in ({}, dict(champion_sha="0"*64), dict(candidate_sha="0"*64)):
        with pytest.raises(ValueError):
            release.run_gate(**(args | change))
    args["settings"] = tmp_path

    def matches(out, players, workers, smoke):
        rule = json.loads((out / "rule.json").read_bytes())
        assert rule["v8"]["passed"] is False
        assert players[0].search.prior == .045 and players[1].search.prior == .08
        return dict(head=dict(seed=SEED, games=4800, wins=1259),
                    candidate=dict(seed=SEED+2000, games=2400, wins=1200),
                    control=dict(seed=SEED+2000, games=2400, wins=1224),
                    timing=dict(seed=SEED+3000, games=20, trade=dict(n=1, p95=49.9),
                                build=dict(n=1, p95=49.9)))

    monkeypatch.setattr(release.gate, "_matches", matches)
    assert not release.run_gate(**args, smoke=True)["passed"]
    assert not (tmp_path / "runs/check/best.pt").exists()
    args["name"] = "pass"
    report = release.run_gate(**args)
    assert report["passed"] and release.run_gate(**args) == report
    dest = tmp_path / "runs/pass/best.pt"
    assert release._digest(dest) == report["checkpoint_sha256"]
    model = NeuralBot(dest, trades=True).model
    assert model.trade_settings["margin"] == .021
    portable.export(dest, tmp_path / "check.npz")
    assert portable.PortableBot(tmp_path / "check.npz").model.trade_settings == model.trade_settings
    original = torch.load(trader, map_location="cpu", weights_only=True)["model"]
    assert all(torch.equal(t, original[k]) for k, t in model.state_dict().items())
    with pytest.raises(ValueError, match="changed"):
        release.run_gate(**(args | dict(seed=SEED+1)))
    selection(tmp_path, {})
    with pytest.raises(ValueError, match="changed"):
        release.run_gate(**args)
