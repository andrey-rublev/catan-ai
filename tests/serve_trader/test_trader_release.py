"""Release selection, backward compatibility and gate boundaries without real artifacts."""
from dataclasses import asdict
import json
from pathlib import Path

import pytest

from catan.rl.portable import PortableBot, PortableModel, export
from catan.rl.search import SearchConfig
from catan.rl.trader_install import passed
from catan.rl.trader_install_config import HARD_ORDER
from catan.server import coach, policies


def checkpoint(path: Path, **metadata: object) -> Path:
    torch = pytest.importorskip("torch")
    from catan.rl.model import PolicyValue

    model = PolicyValue(8, trades=bool(metadata.pop("learned", False)))
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata.setdefault("search", asdict(SearchConfig()))
    torch.save(dict(hidden=8, arch=model.arch, model=model.state_dict(), **metadata), path)
    return path


def test_named_order_and_coach(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(policies, "CHECKPOINTS", tmp_path)
    default = checkpoint(tmp_path / HARD_ORDER[0] / "best.pt", trade_search="selective")
    fallback = checkpoint(tmp_path / HARD_ORDER[1] / "best.pt")
    other = checkpoint(tmp_path / "000-new-copy" / "best.pt", trade_search="active")
    assert policies.checkpoint(None) == default
    assert policies.checkpoint(str(other)) == other
    assert policies.Policy("neural", str(other), trades=True).bot.model.trade_search == "active"
    assert policies.Policy("neural", str(tmp_path / "missing.pt")).kind == "heuristic"
    assert coach.advisor(4, True).bot.model.trade_search == "selective"
    assert coach.advisor(3, True).kind == "heuristic"
    export(default, default.with_name("hard.npz"))
    default.write_bytes(b"broken")
    assert policies.Policy("neural", None).backend == "portable"
    assert coach.advisor(4, True).backend == "portable"
    default.unlink()
    default.with_name("hard.json").write_text("{}")
    assert policies.checkpoint(None) == fallback
    assert coach.advisor(4, True).backend == "torch"
    assert policies.Policy("neural", None, trades=True).bot.model.trade_search is None


@pytest.mark.parametrize("metadata", [
    {"trade_search": "unknown"}, {"trade_search": []}, {"trade_search": False},
    {"trade_search": "selective", "search": None}, {"trade_search": "active", "learned": True},
])
def test_bad_negotiation_metadata(tmp_path: Path, metadata: dict) -> None:
    path = checkpoint(tmp_path / "best.pt", **metadata)
    from catan.rl.model import load_model

    with pytest.raises(ValueError, match="trade_search"):
        load_model(path)


def test_legacy_v5_and_manifest(tmp_path: Path) -> None:
    path = checkpoint(tmp_path / "best.pt", trade_search="selective")
    from catan.rl.agent import NeuralBot

    assert NeuralBot(path, trades=False).negotiating is None
    assert NeuralBot(path, trades=True, greedy=False).negotiating is None
    portable = path.with_name("hard.npz")
    export(path, portable)
    assert PortableBot(portable, trades=False).trader.negotiator is None
    assert PortableBot(portable).trader.negotiator is not None
    manifest = portable.with_suffix(".json")
    meta = json.loads(manifest.read_text())
    assert meta.pop("trade_search") == "selective"
    manifest.write_text(json.dumps(meta))
    assert PortableBot(portable).trader.negotiator is None
    manifest.write_text(json.dumps(dict(meta, trade_search="wrong")))
    with pytest.raises(ValueError, match="trade_search"):
        PortableModel(portable)
    v5 = NeuralBot(checkpoint(tmp_path / "v5.pt", learned=True), trades=True)
    assert v5.v5.learned and v5.v5.negotiator is None
    legacy = NeuralBot(checkpoint(tmp_path / "old.pt"), trades=True)
    assert legacy.model.trade_search is None and legacy.negotiating is None


def test_trader_gate_thresholds() -> None:
    audit = dict(hard=dict(head=dict(games=4800, wins=1259)),
                 medium=dict(candidate=dict(games=2400, wins=1300),
                             control=dict(games=2400, wins=1324)),
                 timing=dict(off=600, different=0, ms=dict(all=dict(p95=49.99))))
    assert passed(audit)
    for record, key, value in [(audit["hard"]["head"], "wins", 1258),
                               (audit["medium"]["candidate"], "wins", 1299),
                               (audit["timing"], "different", 1),
                               (audit["timing"]["ms"]["all"], "p95", 50.)]:
        old = record[key]
        record[key] = value
        assert not passed(audit)
        record[key] = old
