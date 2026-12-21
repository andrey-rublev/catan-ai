"""Confirm the three independent gates and checkpoint protections."""
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from catan.rl import balanced_opening as audit
from catan.rl.model import PolicyValue, load_model
from catan.rl.serving import SEARCH2


def field(name: str, wins: int) -> dict:
    return dict(seed=99, field=["candidate"] + [name] * 3, games=2400,
                table=dict(candidate=dict(seats=2400, wins=wins)))


def test_gate() -> None:
    report = dict(search=asdict(audit.PRESET),
                  champion=field("champion", 642), heuristic=field("heuristic", 1104),
                  latency_ms=dict(seed=2499, choices=500, games=20, p95=49.999))
    assert audit.qualifies(report)
    for key, value in [
        ("champion", field("champion", 641)),
        ("heuristic", field("heuristic", 1103)),
        ("heuristic", field("heuristic", 1104) | {"seed": 100}),
        ("champion", field("plus", 700)),
        ("champion", field("champion", 700) | {"games": 2399}),
        ("search", asdict(SEARCH2["forecast"])),
        ("latency_ms", report["latency_ms"] | {"p95": 50}),
        ("latency_ms", report["latency_ms"] | {"choices": 0}),
    ]:
        assert not audit.qualifies(report | {key: value})


@pytest.mark.parametrize("wins", [641, 642])
def test_publish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wins: int) -> None:
    champion = tmp_path / "source.pt"
    dest = tmp_path / "model"
    model = PolicyValue(8)
    torch.save(dict(hidden=8, model=model.state_dict(), search=asdict(SEARCH2["forecast"])),
               champion)
    original = champion.read_bytes()
    monkeypatch.setattr(audit, "SOURCE", champion)
    monkeypatch.setattr(audit, "DESTINATION", dest)
    monkeypatch.setattr(audit, "worker_pool", ThreadPoolExecutor)

    def match(pool, workers, players, names, games, seed):
        assert games == 2400 and seed == 99
        assert players["candidate"].search == audit.PRESET
        assert players["champion"].search == SEARCH2["forecast"]
        assert names == ["candidate"] + [names[1]] * 3
        return field(names[1], wins if names[1] == "champion" else 1104)

    def latency(path: Path, seed: int) -> dict:
        assert load_model(path).search == audit.PRESET
        return dict(seed=seed, choices=500, games=20, p95=20.)

    monkeypatch.setattr(audit, "match", match)
    monkeypatch.setattr(audit, "pinned_latency", latency)
    output = tmp_path / "report.json"
    audit.audit(99, 1, output, publish=True)
    report = json.loads(output.read_text())
    assert report["passed"] == dest.exists() == (wins == 642)
    assert champion.read_bytes() == original
    if dest.exists():
        published = load_model(dest / "best.pt")
        assert published.search == audit.PRESET
        assert json.loads((dest / "best.json").read_text()) == report
        for key, value in model.state_dict().items():
            assert torch.equal(published.state_dict()[key], value)
        with pytest.raises(FileExistsError):
            audit.audit(99, 1, tmp_path / "another.json", publish=True)
