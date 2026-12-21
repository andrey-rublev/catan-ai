from dataclasses import asdict
import json
from pathlib import Path

import pytest
import torch

from catan.rl import pressure_audit as audit
from catan.rl.model import PolicyValue, load_model


@pytest.fixture
def report() -> dict:
    def field(opponent: str, n: int, wins: int, seed: int) -> dict:
        return dict(games=n, seed=seed, field=["candidate"] + [opponent] * 3,
                    table={"candidate": dict(seats=n, wins=wins)})

    def timing(seed: int) -> dict:
        return dict(seed=seed, games=20, choices=900, p95=49.9, first=[599.] * 20, first_p95=599.)

    rows = {name: dict(search=asdict(preset), latency_ms=timing(8_921_000_320),
                       **field("champion", 320, 80, 8_921_000_000))
            for name, preset in audit.PRESETS.items()}
    return dict(screen=rows, selected="tile", search=asdict(audit.PRESETS["tile"]),
                champion=field("champion", 2400, 642, 9_500_000_000),
                heuristic=field("heuristic", 2400, 1104, 9_500_000_000),
                latency_ms=timing(9_500_002_400))


def test_freeze_selection(report: dict) -> None:
    rows = report["screen"]
    assert audit.select(dict(reversed(list(rows.items())))) == "tile"
    rows["pressure"]["table"]["candidate"]["wins"] += 1
    assert audit.select(rows) == "pressure"
    assert not audit.passed(report)
    rows["pressure"]["latency_ms"]["p95"] = 50
    assert audit.select(rows) == "tile"
    rows["tile"]["latency_ms"].update(first=[600.] * 20, first_p95=600.)
    assert audit.select(rows) == "unblock"
    rows["tile"]["seed"] += 1
    with pytest.raises(ValueError):
        audit.select(rows)
    with pytest.raises(ValueError):
        audit.select({})


def test_gate_boundaries(report: dict) -> None:
    assert audit.passed(report)
    for name in ("champion", "heuristic"):
        field = report[name]
        for key in ("wins", "seats"):
            row = field["table"]["candidate"]
            row[key] -= 1
            assert not audit.passed(report)
            row[key] += 1
        for mismatch in (dict(seed=0), dict(player_trades=True), dict(mixed=True)):
            assert not audit.passed(report | {name: field | mismatch})
    assert not audit.passed(report | dict(search=asdict(audit.BASE)))
    for mismatch in (dict(p95=50), dict(first=[600.] * 20, first_p95=600.),
                     dict(first=[599.] * 19), dict(first_p95=10.), dict(seed=42)):
        assert not audit.passed(report | dict(latency_ms=report["latency_ms"] | mismatch))


def test_install_and_confirmation_guards(report: dict, tmp_path: Path,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    src, dest = tmp_path / "source.pt", tmp_path / "candidate"
    monkeypatch.setattr(audit, "SOURCE", src)
    monkeypatch.setattr(audit, "DESTINATION", dest)
    weights = PolicyValue(8).state_dict()
    torch.save(dict(hidden=8, model=weights, search=asdict(audit.BASE)), src)
    report.update(audit.digests())
    for key in ("champion_sha256", "planner_sha256", "selected"):
        with pytest.raises(ValueError):
            audit.install(report | {key: "changed"})
    assert not dest.exists()
    audit.install(report)
    path = dest / "best.pt"
    model = load_model(path)
    assert model.search == audit.PRESETS["tile"]
    assert all(torch.equal(weights[k], v) for k, v in model.state_dict().items())
    saved = path.read_bytes()
    with pytest.raises(FileExistsError):
        audit.install(report)
    assert path.read_bytes() == saved
    (tmp_path / "frozen.json").write_text(json.dumps(report), encoding="utf-8")
    (tmp_path / "confirmation").mkdir()
    with pytest.raises(FileExistsError):
        audit.confirm(tmp_path, 1, False)


def test_recorded_gate_and_losses() -> None:
    from catan.rl.evaluate import wilson

    docs = Path(__file__).resolve().parents[2] / "docs"

    def read(suffix: str) -> dict:
        return json.loads((docs / f"robber_pressure{suffix}.json").read_text(encoding="utf-8"))

    frozen, result, losses, tiles = (read(k) for k in ("_frozen", "", "_losses", "_tiles"))
    assert frozen == {key: result[key] for key in frozen}
    assert audit.select(frozen["screen"]) == result["selected"] == "tile"
    assert losses["games_per_field"] == 1200
    assert losses["seed"] == audit.SCREEN_SEED
    assert losses["seed"] + 1200 < audit.SEED
    for rival, seats in (("champion", 4800), ("heuristic", 1200)):
        sample = losses[rival]
        assert sample["losses"]["seats"] + sample["wins"]["seats"] == seats
        assert len(sample["probes"]) == 9
        for probe in sample["probes"].values():
            assert 0 <= probe["losses"] <= sample["losses"]["seats"]
            assert 0 <= probe["wins"] <= sample["wins"]["seats"]
        field = result[rival]
        row = field["table"]["candidate"]
        assert field["seed"] == audit.SEED and row["seats"] == field["games"] == 2400
        assert row["rate"] == row["wins"] / 2400
        assert (row["low"], row["high"]) == pytest.approx(wilson(row["wins"], 2400))
    assert tiles["placements"] == sum(losses["champion"][k]["events"]["placements"]
                                      for k in ("wins", "losses"))
    head = result["champion"]
    assert 600 + head["gained"] - head["lost"] == head["table"]["candidate"]["wins"] == 627
    assert result["heuristic"]["table"]["candidate"]["wins"] == 1200
    assert audit.valid_timing(result["latency_ms"], audit.SEED + 2400)
    assert audit.passed(result) is result["passed"] is False
