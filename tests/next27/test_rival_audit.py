import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import pytest
import torch

from catan.rl import rival_audit as audit
from catan.rl.model import PolicyValue, load_model


@pytest.fixture
def report() -> dict:
    def field(name, wins, games, seed):
        return dict(field=["candidate"] + [name] * 3, games=games, seed=seed,
                    table=dict(candidate=dict(wins=wins, seats=games)))

    def timing(seed):
        return dict(seed=seed, games=20, choices=970, p95=49.99)

    rows = {name: dict(search=asdict(preset), latency_ms=timing(8_921_000_320),
                       **field("champion", 80, 320, 8_921_000_000))
            for name, preset in audit.PRESETS.items()}
    return dict(screen=rows, selected="rival_blend", search=asdict(audit.PRESETS["rival_blend"]),
                champion=field("champion", 642, 2400, 9_200_000_000),
                heuristic=field("heuristic", 1104, 2400, 9_200_000_000),
                latency_ms=timing(9_200_002_400))


def test_selection(report: dict) -> None:
    rows = report["screen"]
    assert audit.select(dict(reversed(list(rows.items())))) == "rival_blend"
    rows["rival_full"]["table"]["candidate"]["wins"] += 1
    assert audit.select(rows) == "rival_full"
    assert not audit.passed(report)
    rows["rival_full"]["latency_ms"]["p95"] = 50
    assert audit.select(rows) == "rival_blend"
    rows["rival_blend"]["latency_ms"]["p95"] = 51
    assert audit.select(rows) == "rival_full"
    rows["rival_full"]["seed"] += 1
    with pytest.raises(ValueError):
        audit.select(rows)
    with pytest.raises(ValueError):
        audit.select({})


def test_boundaries(report: dict) -> None:
    assert audit.passed(report)
    for field in ("champion", "heuristic"):
        for key in ("seats", "wins"):
            row = report[field]["table"]["candidate"]
            row[key] -= 1
            assert not audit.passed(report)
            row[key] += 1
        assert not audit.passed(report | {field: report[field] | {"mixed": True}})
    assert not audit.passed(report | {"search": asdict(audit.BASE)})
    assert not audit.passed(report | {"latency_ms": report["latency_ms"] | {"p95": 50}})
    for key in ("champion", "heuristic", "latency_ms"):
        report[key]["seed"] += 1
    assert not audit.passed(report)


def test_publication(report: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, dest = tmp_path / "source.pt", tmp_path / "candidate"
    monkeypatch.setattr(audit, "SOURCE", source)
    monkeypatch.setattr(audit, "DESTINATION", dest)
    weights = PolicyValue(8).state_dict()
    torch.save(dict(hidden=8, model=weights, search=asdict(audit.BASE)), source)
    with pytest.raises(ValueError):
        audit.install(report | {"champion_sha256": "changed"})
    report["champion_sha256"] = sha256(source.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        audit.install(report | {"selected": "rival_full"})
    assert not dest.exists()
    audit.install(report)
    path = dest / "best.pt"
    model = load_model(path)
    assert model.search == audit.PRESETS["rival_blend"]
    assert all(torch.equal(weights[k], v) for k, v in model.state_dict().items())
    saved = path.read_bytes()
    with pytest.raises(FileExistsError):
        audit.install(report)
    assert path.read_bytes() == saved


def test_confirmation_directory_is_exclusive(report: dict, tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "source.pt"
    source.write_bytes(b"test")
    monkeypatch.setattr(audit, "SOURCE", source)
    report["champion_sha256"] = sha256(source.read_bytes()).hexdigest()
    (tmp_path / "frozen.json").write_text(json.dumps(report), encoding="utf-8")
    (tmp_path / "confirmation").mkdir()
    with pytest.raises(FileExistsError):
        audit.confirm(tmp_path, 1, False)


def test_rotation_forks_match_independent_games() -> None:
    from catan.bots import HeuristicBot
    from catan.engine import Game, Phase

    class Paired:
        def act(self, game: Game, moves: list[int]) -> int:
            a = champion.act(game, moves)
            self.options = {"same": a, "first": moves[0], "last": moves[-1]}
            return a

    champion = HeuristicBot()
    seed = 461
    result = audit.rotations(seed, Paired(), champion, ("same", "first", "last"))
    assert result["winners"]["same"] == [result["baseline"]] * 4
    for name, idx in (("first", 0), ("last", -1)):
        for seat in range(4):
            game = Game.new(seed=seed)
            while not game.is_over:
                moves = game.legal_actions()
                if (game.state.phase == Phase.SETUP_SETTLEMENT
                        and game.state.setup_index == seat < 3):
                    game.step(moves[idx])
                else:
                    game.step(champion.act(game, moves))
            assert result["winners"][name][seat] == game.winner


def test_recorded_gate() -> None:
    from catan.rl.evaluate import wilson

    docs = Path(__file__).resolve().parents[2] / "docs"
    report = json.loads((docs / "rival_opening.json").read_text(encoding="utf-8"))
    frozen = json.loads((docs / "rival_opening_frozen.json").read_text(encoding="utf-8"))
    assert {key: report[key] for key in frozen} == frozen
    assert audit.select(report["screen"]) == report["selected"] == "rival_blend"
    assert report["search"] == asdict(audit.PRESETS["rival_blend"])
    assert report["champion"]["changed"] == [171, 167, 175]
    assert report["champion"]["table"]["candidate"]["wins"] == 637
    assert report["heuristic"]["table"]["candidate"]["wins"] == 1184
    for name in ("champion", "heuristic"):
        field = report[name]
        assert field["field"] == ["candidate"] + [name] * 3
        row = field["table"]["candidate"]
        assert field["games"] == row["seats"] == 2400 and field["seed"] == 9_200_000_000
        assert row["rate"] == row["wins"] / 2400
        assert (row["low"], row["high"]) == pytest.approx(wilson(row["wins"], 2400))
    assert report["latency_ms"]["seed"] == 9_200_002_400
    assert report["latency_ms"]["choices"] == 1011
    assert 0 < report["latency_ms"]["p95"] < 50
    assert audit.passed(report) is report["passed"] is False
