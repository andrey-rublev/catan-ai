"""Check frozen v8 selections against both real room policy backends."""
from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil

import pytest

from catan.bots import HeuristicBot
from catan.engine import Game, actions as A
from catan.rl import league, portable
from catan.rl.trader_install_config import PLAN_BOUNDS, TRADE_BOUNDS, trade_settings
from catan.rl.trading import room_moves
from catan.rl.v8_policy import PLAN, SOURCE, TRADE, build, parameters
from catan.rl.v8_protocol import freeze
from catan.server import coach, policies


def test_tuned_schema() -> None:
    for bounds, scales in ((TRADE_BOUNDS, TRADE), (PLAN_BOUNDS, PLAN)):
        assert bounds == {k: (v.decode(-2), v.decode(2)) for k, v in scales.items()}
    base = parameters({})
    settings = {"version": 1, **{k: base[k] for k in TRADE}}
    search = {"joint": True, **{k: base[k] for k in PLAN}}
    data = dict(trade_search="tuned", trade_settings=settings, search=search)
    assert trade_settings(data) == settings
    for bad in (None, [], {}, dict(settings, extra=1), dict(settings, version=True),
                dict(settings, version=2), dict(settings, worlds=6.), dict(settings, limit=11),
                dict(settings, risk=float("nan")), dict(settings, margin=float("inf")),
                dict(settings, allowance="0.01"), dict(settings, road=False)):
        with pytest.raises(ValueError, match="trade_settings"):
            trade_settings(dict(data, trade_settings=bad))
    for change in (dict(trade_search="selective"), dict(search=None),
                   dict(search=dict(search, defense_vp=8.)), dict(search=dict(search, prior=1))):
        with pytest.raises(ValueError):
            trade_settings(data | change)


@pytest.fixture
def run(tmp_path: Path) -> Path:
    pytest.importorskip("torch")
    if not SOURCE.exists():
        pytest.skip("Requires the released v6a-trader checkpoint")
    (tmp_path / SOURCE).parent.mkdir(parents=True)
    shutil.copyfile(SOURCE, tmp_path / SOURCE)
    return tmp_path


def record(run: Path, point: dict) -> dict:
    chosen = freeze(point, "a" * 64)
    summary = dict(confirmation={"passed": True}, selected=0, finalists=[chosen],
                   sha256=chosen["sha256"], source_sha256=chosen["source_sha256"],
                   code_sha256=chosen["code_sha256"])
    (run / "selected.json").write_text(json.dumps(chosen))
    (run / "summary.json").write_text(json.dumps(summary))
    return summary


def test_tuned_install_guards(run: Path) -> None:
    import torch
    from catan.rl.tuned_install import install

    for change in (dict(confirmation={"passed": False}), dict(sha256="0" * 64)):
        summary = record(run, {"risk": 1})
        (run / "summary.json").write_text(json.dumps(summary | change))
        with pytest.raises(ValueError):
            install(run, "candidate", run)
    summary = record(run, {"risk": 1})
    summary["finalists"][0]["parameters"]["risk"] = .2
    (run / "selected.json").write_text(json.dumps(summary["finalists"][0]))
    (run / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="hash"):
        install(run, "candidate", run)
    summary = record(run, {"risk": 1})
    dest = install(run, "candidate", run)
    saved = torch.load(dest, map_location="cpu", weights_only=True)
    assert saved["metrics"]["v8"] == summary["finalists"][0]
    original = torch.load(SOURCE, map_location="cpu", weights_only=True)["model"]
    assert len(original) == len(saved["model"]) == 36
    assert all(torch.equal(t, saved["model"][k]) for k, t in original.items())
    with pytest.raises(FileExistsError):
        install(run, "candidate", run)
    (run / SOURCE).write_bytes(b"wrong checkpoint")
    with pytest.raises(ValueError, match="SHA-256"):
        install(run, "other", run)


@pytest.mark.parametrize("offset,sign,games", [(0, 1, 3), (3, -1, 3), (6, 0, 2)])
def test_tuned_parity(run: Path, monkeypatch: pytest.MonkeyPatch,
                      offset: int, sign: int, games: int) -> None:
    from catan.rl.tuned_install import install

    point = {k: sign for k in TRADE | PLAN}
    record(run, point)
    path = install(run, "candidate", run)
    portable.export(path, path.with_name("hard.npz"))
    monkeypatch.setattr(policies, "CHECKPOINTS", run / "checkpoints")
    monkeypatch.setattr(policies, "HARD_ORDER", ("candidate",))
    direct = build(league.export(SOURCE, run / "source.npz"), point if sign else None)
    bots = [policies.Policy("neural", None, trades=True)]
    assert bots[0].backend == "torch"
    path.rename(path.with_suffix(".held"))
    bots.append(policies.Policy("neural", None, trades=True))
    assert bots[1].backend == "portable"
    advisor = coach.advisor(4, True)
    assert advisor.backend == "portable"
    for policy in bots:
        model = policy.bot.model
        assert model.trade_settings == {"version": 1, **{k: parameters(point)[k] for k in TRADE}}
        assert all(asdict(model.search)[k] == parameters(point)[k] for k in PLAN)
    assert policies.Policy("neural", None, trades=False).bot.trader.negotiator is None
    rival = HeuristicBot()
    counts = Counter()
    # Run a short room regression by default. Full audit plays all eight to completion.
    full = os.environ.get("CATAN_TUNED_AUDIT") == "1"
    for i in range(offset, offset + (games if full else 1)):
        game = Game.new(seed=1_600_000_000_000 + i, player_trades=True)
        while not game.is_over:
            moves = room_moves(game)
            if game.current_player == i % 4:
                action = direct.act(game, moves)
                for policy in bots:
                    assert policy.choose(game) == action
                if action >= A.OFFER and not counts["coach"] and len(moves) > 1:
                    view = game.state.public_view(game.current_player)
                    assert coach.shortlist(advisor, view, moves)[0] == action
                    counts["coach"] += 1
                    if not full:
                        break
                counts["total"] += 1
                counts["choices"] += len(moves) > 1
                counts[A.decode(action).kind.name] += 1
            else:
                action = A.ACCEPT if A.ACCEPT in moves else rival.act(game, moves)
            game.step(action)
    print(sign, dict(counts))
    assert counts["coach"] and counts["choices"]
