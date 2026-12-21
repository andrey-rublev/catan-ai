"""Check the screen and publication safeguards with small synthetic models."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import pytest
import torch

from catan.rl import combined_search as audit
from catan.rl.model import PolicyValue, load_model
from catan.rl.serving import SEARCH2


@pytest.fixture
def report() -> dict:
    def field(name: str, wins: int, seed: int, count: int) -> dict:
        return dict(seed=seed, games=count, field=["candidate"] + [name] * 3,
                    table=dict(candidate=dict(seats=count, wins=wins)))

    rows = {name: dict(search=asdict(preset), **field("champion", 80, audit.SCREEN_SEED, 320))
            for name, preset in audit.PRESETS.items()}
    rows["light_finish"]["table"]["candidate"]["wins"] = 81
    seed = audit.CONFIRM_SEED
    return dict(screen=rows, selected="light_finish", search=asdict(audit.PRESETS["light_finish"]),
                champion=field("champion", 642, seed, 2400),
                heuristic=field("heuristic", 1104, seed, 2400),
                latency_ms=dict(seed=seed + 2400, games=20, choices=1000, p95=49.99))


def test_selection_and_ties(report: dict) -> None:
    rows = report["screen"]
    assert audit.select(rows) == "light_finish"
    rows["combined"]["table"]["candidate"]["wins"] = 81
    assert audit.select(dict(reversed(list(rows.items())))) == "combined"
    assert not audit.passed(report)
    rows["combined"]["seed"] += 1
    with pytest.raises(ValueError):
        audit.select(rows)
    del rows["combined"]
    with pytest.raises(ValueError):
        audit.select(rows)


@pytest.mark.parametrize("fault", ["champion", "heuristic", "latency", "search", "seed"])
def test_gate_recomputes_results(report: dict, fault: str) -> None:
    assert audit.passed(report)
    report["passed"] = True
    if fault in ("champion", "heuristic"):
        report[fault]["table"]["candidate"]["wins"] -= 1
    elif fault == "latency":
        report["latency_ms"]["p95"] = 50.
    elif fault == "search":
        report["search"] = asdict(audit.BASE)
    else:
        for key in ("champion", "heuristic", "latency_ms"):
            report[key]["seed"] -= 10000
    assert not audit.passed(report)


def test_exclusive_install(report: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, dest = tmp_path / "source.pt", tmp_path / "new"
    monkeypatch.setattr(audit, "SOURCE", source)
    monkeypatch.setattr(audit, "DESTINATION", dest)
    weights = PolicyValue(8).state_dict()
    torch.save(dict(hidden=8, model=weights, search=asdict(SEARCH2["forecast"])), source)
    with pytest.raises(ValueError):
        audit.install(report | {"champion_sha256": "changed"})
    report["champion_sha256"] = sha256(source.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        audit.install(report | {"selected": "finish"})
    assert not dest.exists()
    audit.install(report)
    path = dest / "best.pt"
    model = load_model(path)
    assert model.search == audit.PRESETS["light_finish"]
    assert all(torch.equal(tensor, weights[k]) for k, tensor in model.state_dict().items())
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        audit.install(report)
    assert path.read_bytes() == original
