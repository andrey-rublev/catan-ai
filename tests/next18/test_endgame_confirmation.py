"""Verify the recorded Task 18 confirmation without replaying the league."""
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from catan.rl import balanced_opening as audit
from catan.rl.evaluate import wilson


def test_recorded_endgame_audit() -> None:
    path = Path(__file__).resolve().parents[2] / "docs" / "endgame.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["search"] == asdict(audit.ENDGAME)
    for name in ("champion", "heuristic"):
        field = report[name]
        assert field["seed"] == 8_319_000_000
        assert field["field"] == ["candidate"] + [name] * 3
        row = field["table"]["candidate"]
        assert field["games"] == row["seats"] == 2400
        assert row["wins"] + field["table"][name]["wins"] + field["draws"] == 2400
        assert row["rate"] == pytest.approx(row["wins"] / 2400)
        assert (row["low"], row["high"]) == pytest.approx(wilson(row["wins"], 2400))
    assert report["champion"]["table"]["candidate"]["wins"] == 625
    timing = report["latency_ms"]
    assert timing["seed"] == 8_319_002_400 and timing["games"] == 20
    assert report["heuristic"]["table"]["candidate"]["wins"] == 1197
    assert timing["choices"] == 1029 and 0 < timing["p95"] < 50
    assert audit.qualifies(report, audit.ENDGAME) is report["passed"] is False
