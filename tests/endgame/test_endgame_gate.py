"""Check the endgame thresholds and prevent checkpoint replacement."""
from dataclasses import asdict
from pathlib import Path

import pytest

from catan.rl import balanced_opening as audit


def test_endgame_thresholds() -> None:
    def field(rival: str, wins: int) -> dict:
        return dict(seed=88, field=["candidate"] + [rival] * 3, games=2400,
                    table=dict(candidate=dict(seats=2400, wins=wins)))

    result = dict(search=asdict(audit.ENDGAME),
                  champion=field("champion", 642), heuristic=field("heuristic", 1104),
                  latency_ms=dict(seed=2488, games=20, choices=1000, p95=49.99))
    assert audit.qualifies(result, audit.ENDGAME)
    assert not audit.qualifies(result)
    for key, value in [
        ("search", asdict(audit.PRESET)),
        ("champion", field("champion", 641)),
        ("heuristic", field("heuristic", 1103)),
        ("latency_ms", result["latency_ms"] | {"p95": 50}),
    ]:
        assert not audit.qualifies(result | {key: value}, audit.ENDGAME)


def test_endgame_destination_is_exclusive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dest = tmp_path / "existing"
    dest.mkdir()
    original = dest / "best.pt"
    original.write_bytes(b"keep")
    monkeypatch.setattr(audit, "ENDGAME_DESTINATION", dest)
    with pytest.raises(FileExistsError):
        audit.audit(88, 1, tmp_path / "audit.json", publish=True, endgame=True)
    assert original.read_bytes() == b"keep"
