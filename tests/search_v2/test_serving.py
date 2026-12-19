from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import pytest
import torch

from catan.rl.model import PolicyValue, load_model
from catan.rl.serving import SEARCH2, publish_search2, qualifies_search2


def audit() -> dict:
    def field(rival: str, wins: int) -> dict:
        return dict(seed=7_100_000_000, games=2400, field=["candidate"] + [rival] * 3,
                    table=dict(candidate=dict(wins=wins, seats=2400)))

    return dict(variant="forecast", search=asdict(SEARCH2["forecast"]),
                latency_ms=dict(mean=150, p95=400, maximum=2000, choices=1000),
                plus=field("plus", 642), heuristic=field("heuristic", 984))


@pytest.mark.parametrize("metric", ["mean", "p95", "maximum"])
def test_latency_gate(metric: str) -> None:
    result = audit()
    assert qualifies_search2(result)
    result["latency_ms"][metric] += .001
    assert not qualifies_search2(result)


@pytest.mark.parametrize("rival", ["plus", "heuristic"])
def test_gate_counts_and_seeds(rival: str) -> None:
    result = audit()
    result[rival]["table"]["candidate"]["wins"] -= 1
    assert not qualifies_search2(result)
    for field, value in (("seed", 7_100_000_001), ("games", 320)):
        result = audit()
        result[rival][field] = value
        assert not qualifies_search2(result)
    result = audit()
    result["plus"]["seed"] = result["heuristic"]["seed"] = 7_000_000_000
    assert not qualifies_search2(result)


def test_publication(tmp_path: Path) -> None:
    result = audit()
    model = PolicyValue(16, 1)
    for name, key in (("v3a", "sha256"), ("v3a-plus", "plus_sha256")):
        path = tmp_path / "checkpoints" / name / "best.pt"
        path.parent.mkdir(parents=True)
        torch.save(dict(hidden=16, arch=model.arch, model=model.state_dict()), path)
        result[key] = sha256(path.read_bytes()).hexdigest()
    dest = tmp_path / "checkpoints/v3a-search2"
    assert not publish_search2(tmp_path, {**result, "latency_ms": dict(
        mean=151, p95=300, maximum=500, choices=1)})
    with pytest.raises(ValueError):
        publish_search2(tmp_path, {**result, "sha256": "unrelated"})
    with pytest.raises(ValueError):
        publish_search2(tmp_path, {**result, "search": {}})
    assert not dest.exists()
    assert publish_search2(tmp_path, result)
    loaded = load_model(dest / "best.pt")
    assert loaded.search == SEARCH2["forecast"]
    for key, value in loaded.state_dict().items():
        assert torch.equal(model.state_dict()[key], value)
    before = (dest / "best.pt").read_bytes()
    with pytest.raises(FileExistsError):
        publish_search2(tmp_path, result)
    assert (dest / "best.pt").read_bytes() == before
