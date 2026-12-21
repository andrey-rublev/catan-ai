import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from catan.rl import distilled_audit as audit
from catan.rl.model import PolicyValue, load_model


@pytest.fixture
def report() -> dict:
    def field(name, wins, games, seed):
        return dict(field=["candidate"] + [name] * 3, games=games, seed=seed,
                    table=dict(candidate=dict(wins=wins, seats=games)))

    def timer(seed):
        return dict(seed=seed, games=20, choices=970, p95=49.99,
                    first=[599.] * 20, first_p95=599.)

    rows = {name: dict(search=asdict(preset), latency_ms=timer(8_921_000_320),
                       **field("champion", 80, 320, 8_921_000_000))
            for name, preset in audit.PRESETS.items()}
    return dict(screen=rows, selected="distilled_blend",
                search=asdict(audit.PRESETS["distilled_blend"]),
                champion=field("champion", 642, 2400, 9_300_000_000),
                heuristic=field("heuristic", 1104, 2400, 9_300_000_000),
                latency_ms=timer(9_300_002_400))


def test_selection(report: dict) -> None:
    rows = report["screen"]
    assert audit.select(dict(reversed(list(rows.items())))) == "distilled_blend"
    rows[audit.COMBO]["table"]["candidate"]["wins"] += 1
    assert audit.select(rows) == audit.COMBO
    assert not audit.passed(report)
    rows[audit.COMBO]["latency_ms"]["p95"] = 50
    assert audit.select(rows) == "distilled_blend"
    rows["distilled_blend"]["latency_ms"].update(first=[600.] * 20, first_p95=600.)
    assert audit.select(rows) == "distilled_full"
    rows["distilled_full"]["latency_ms"]["p95"] = 52
    rows["distilled_blend"]["latency_ms"]["p95"] = 51
    assert audit.select(rows) == audit.COMBO
    rows[audit.COMBO]["seed"] += 1
    with pytest.raises(ValueError):
        audit.select(rows)
    with pytest.raises(ValueError):
        audit.select({})


def test_strict_boundaries(report: dict) -> None:
    assert audit.passed(report)
    for field in ("champion", "heuristic"):
        for key in ("seats", "wins"):
            row = report[field]["table"]["candidate"]
            row[key] -= 1
            assert not audit.passed(report)
            row[key] += 1
        assert not audit.passed(report | {field: report[field] | {"mixed": True}})
    assert not audit.passed(report | {"search": asdict(audit.BASE)})
    for changes in (dict(p95=50), dict(first=[600.] * 20, first_p95=600.),
                    dict(first=[599.] * 19), dict(first_p95=1.)):
        assert not audit.passed(report | {"latency_ms": report["latency_ms"] | changes})
    for key in ("champion", "heuristic", "latency_ms"):
        report[key]["seed"] += 1
    assert not audit.passed(report)


def test_new_destination_only(report: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, dest = tmp_path / "source.pt", tmp_path / "candidate"
    monkeypatch.setattr(audit, "SOURCE", source)
    monkeypatch.setattr(audit, "DESTINATION", dest)
    weights = PolicyValue(8).state_dict()
    torch.save(dict(hidden=8, model=weights, search=asdict(audit.BASE)), source)
    report.update(audit.digests())
    for key in ("champion_sha256", "weights_sha256", "selected"):
        with pytest.raises(ValueError):
            audit.install(report | {key: "changed"})
    assert not dest.exists()
    audit.install(report)
    path = dest / "best.pt"
    model = load_model(path)
    assert model.search == audit.PRESETS[report["selected"]]
    assert all(torch.equal(weights[k], v) for k, v in model.state_dict().items())
    saved = path.read_bytes()
    with pytest.raises(FileExistsError):
        audit.install(report)
    assert path.read_bytes() == saved
    (tmp_path / "frozen.json").write_text(json.dumps(report), encoding="utf-8")
    (tmp_path / "confirmation").mkdir()
    with pytest.raises(FileExistsError):
        audit.confirm(tmp_path, 1, False)


def test_no_shortcut_for_rollouts(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        audit.opening_league(None, audit.Player(search=audit.BASE), (audit.COMBO,),
                             8_921_000_000, 4, tmp_path / "invalid.json")


def test_recorded_gate() -> None:
    from catan.rl.evaluate import wilson

    docs = Path(__file__).resolve().parents[2] / "docs"

    def read(suffix: str) -> dict:
        return json.loads((docs / f"distilled_rival{suffix}.json").read_text(encoding="utf-8"))

    frozen, result, fit = read("_frozen"), read(""), read("_fit")
    assert {key: result[key] for key in frozen} == frozen
    assert frozen["selected"] == audit.select(result["screen"]) == "distilled_blend"
    for key in ("weights_sha256", "champion_sha256"):
        assert fit[key] == frozen[key]
    assert fit["train_seed"] + fit["train_boards"] <= fit["test_seed"]
    for pick in ("first", "return"):
        for policy in ("draft", "distilled"):
            row = fit[pick][policy]
            assert 0 <= row["top1"] <= row["top3"] <= row["n"] == 4 * fit["test_boards"]
    for name in ("champion", "heuristic"):
        field = result[name]
        row = field["table"]["candidate"]
        assert field["seed"] == 9_300_000_000 and field["games"] == row["seats"] == 2400
        assert field["field"] == ["candidate"] + [name] * 3
        assert row["rate"] == row["wins"] / 2400
        assert (row["low"], row["high"]) == pytest.approx(wilson(row["wins"], 2400))
    head = result["champion"]
    assert sum(head["changed"]) == 476
    assert 600 + head["gained"] - head["lost"] == head["table"]["candidate"]["wins"] == 599
    assert audit.valid_timing(result["latency_ms"], 9_300_002_400)
    assert audit.passed(result) is result["passed"] is False
