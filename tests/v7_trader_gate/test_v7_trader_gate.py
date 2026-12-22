"""Gate checks use synthetic results and never play production boards."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import pytest
import torch

from catan.rl import v7_trader_gate as gate
from catan.rl.model import PolicyValue, load_model
from catan.rl.search import SearchConfig
from catan.rl.train import save


def passing() -> dict:
    head, paired, timer = gate.seeds(False)
    return dict(rule=dict(smoke=False),
                head=dict(seed=head.start, games=4800, wins=1259),
                candidate=dict(seed=paired.start, games=2400, wins=1276),
                control=dict(seed=paired.start, games=2400, wins=1300),
                timing=dict(seed=timer.start, games=20, trade=dict(n=1, p95=49.999),
                            build=dict(n=1, p95=49.999)))


@pytest.mark.parametrize("field,key,value", [
    ("head", "wins", 1258), ("head", "games", 4799),
    ("candidate", "wins", 1275), ("control", "games", 2399),
    ("control", "seed", 123), ("timing", "games", 19),
    ("timing", "trade", dict(n=1, p95=50)), ("timing", "build", dict(n=1, p95=50)),
    ("timing", "trade", dict(n=0, p95=None)), ("rule", "smoke", True),
])
def test_boundaries(field: str, key: str, value: object) -> None:
    report = passing()
    assert gate.passed(report)
    report[field][key] = value
    assert not gate.passed(report)


def test_ranges() -> None:
    real, smoke = gate.seeds(False), gate.seeds(True)
    assert real[0].start == 1_300_000_000_000
    assert list(map(len, real)) == [1200, 600, 20]
    assert all(r.start >= real[0].start for r in (*real, *smoke))
    gate.check_ranges([*real, *smoke])


def test_missing_summary_and_generation_zero(tmp_path: Path) -> None:
    source = tmp_path / "runs/test"
    source.mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        gate.run_gate("test", 1, root=tmp_path)
    gate.save_json(dict(selected=0, confirmation=dict(passed=False)), source / "summary.json")
    result = gate.run_gate("test", 1, root=tmp_path)
    assert result["skipped"] and not result["passed"]
    assert not (tmp_path / "runs/test-trader/best.pt").exists()
    assert gate.run_gate("test", 1, root=tmp_path) == result


@pytest.fixture
def source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    src = tmp_path / "runs/test"
    (src / "2").mkdir(parents=True)
    data = dict(model=PolicyValue(8).state_dict(), hidden=8, update=2,
                arch={"blocks": 0}, search=asdict(SearchConfig(samples=3)))
    save(data, src / "selected.pt")
    frozen = src / "2/candidate.pt"
    save(dict(data, steps=5), frozen)
    gate.save_json(dict(selected=2, confirmation=dict(passed=False),
                        sha256=sha256(frozen.read_bytes()).hexdigest()), src / "summary.json")
    control = tmp_path / gate.SOURCE
    control.parent.mkdir(parents=True)
    save(dict(data, trade_search="selective"), control)
    monkeypatch.setattr(gate, "DIGEST", sha256(control.read_bytes()).hexdigest())
    return src


def test_resume(tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "runs/test-trader-smoke"
    out.mkdir()
    (out / "candidate.npz").write_bytes(b"incomplete export")
    (out / "control.tmp").touch()
    hard, paired, timer = gate.seeds(True)
    calls = []

    def board(players, seed, vs_hard):
        assert (out / "rule.json").is_file()
        assert players[0].search.samples == 3
        assert vs_hard == (seed in hard)
        calls.append(seed)
        return dict(seed=seed, cpu=1., winners=[[0, 1, 2, None]] * (1 if vs_hard else 2))

    def interrupt(players, seed, vs_hard):
        if seed != hard[1]:
            raise RuntimeError("interrupted")
        return board(players, seed, vs_hard)

    def timing(player, point, seed, games):
        assert point is None and seed == timer.start and games == len(timer)
        return dict(passing()["timing"], seed=seed, games=games)

    monkeypatch.setattr(gate, "worker_pool", ThreadPoolExecutor)
    monkeypatch.setattr(gate, "board", interrupt)
    monkeypatch.setattr(gate, "timing", timing)
    with pytest.raises(RuntimeError, match="interrupted"):
        gate.run_gate("test", 1, True, tmp_path)
    first = out / "boards" / f"{hard[1]}.json"
    original = first.read_bytes()
    assert not (out / "result.json").exists()
    selected = source / "selected.pt"
    raw = selected.read_bytes()
    selected.write_bytes(raw + b"changed")
    with pytest.raises(ValueError, match="inputs changed"):
        gate.run_gate("test", 1, True, tmp_path)
    selected.write_bytes(raw)
    monkeypatch.setattr(gate, "board", board)
    report = gate.run_gate("test", 2, True, tmp_path)
    assert not report["passed"] and not report["rule"]["v7_passed"]
    assert not (out / "best.pt").exists()
    assert report["head"]["wins"] == 3 * len(hard)
    assert report["candidate"]["draws"] == report["control"]["draws"] == len(paired)
    assert first.read_bytes() == original
    assert gate.run_gate("test", 1, True, tmp_path) == report
    assert sorted(calls) == [*hard, *paired]


def test_frozen_mismatch(tmp_path: Path, source: Path) -> None:
    path = source / "selected.pt"
    data = torch.load(path, weights_only=True)
    data["model"]["first.bias"] += 1
    save(data, path)
    with pytest.raises(ValueError, match="tensors"):
        gate.run_gate("test", 1, True, tmp_path)


def test_pruned_generation(tmp_path: Path, source: Path) -> None:
    frozen = source / "2/candidate.pt"
    gate.export(frozen, frozen.with_suffix(".npz"))
    frozen.unlink()
    rule = dict(generation=2)
    gate._players(source, tmp_path, tmp_path / gate.SOURCE, rule)
    selected = source / "selected.pt"
    data = torch.load(selected, weights_only=True)
    data["model"]["value.bias"] += 1
    save(data, selected)
    with pytest.raises(ValueError, match="tensors"):
        gate._players(source, tmp_path, tmp_path / gate.SOURCE, rule)


def test_frozen_hash(tmp_path: Path, source: Path) -> None:
    (source / "2/candidate.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Frozen generation SHA"):
        gate.run_gate("test", 1, True, tmp_path)


def test_wrong_control(tmp_path: Path, source: Path) -> None:
    (tmp_path / gate.SOURCE).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="v6a-trader"):
        gate.run_gate("test", 1, True, tmp_path)


def test_checkpoint_roundtrip(tmp_path: Path, source: Path) -> None:
    report = passing()
    model = load_model(source / "selected.pt")
    report["rule"]["search"] = asdict(model.search)
    digest = gate._checkpoint(source, tmp_path, report)
    path = tmp_path / "best.pt"
    assert sha256(path.read_bytes()).hexdigest() == digest
    loaded = load_model(path)
    assert loaded.trade_search == "selective" and loaded.search == model.search
    assert all(torch.equal(model.state_dict()[k], v) for k, v in loaded.state_dict().items())


def test_local_export(tmp_path: Path) -> None:
    src = Path("runs/v7-smoke")
    if not all(path.is_file() for path in (src / "summary.json", src / "selected.pt", gate.SOURCE)):
        pytest.skip("Local v7 smoke selection or v6a-trader unavailable")
    summary = json.loads((src / "summary.json").read_bytes())
    if not summary["selected"]:
        pytest.skip("No trained generation")
    assert sha256(gate.SOURCE.read_bytes()).hexdigest() == gate.DIGEST
    rule = dict(generation=summary["selected"], frozen_sha256=summary["sha256"])
    player, _ = gate._players(src, tmp_path, gate.SOURCE, rule)
    assert player.search == load_model(src / "selected.pt").search
