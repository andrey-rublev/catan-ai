"""Verify the frozen Task 16 result without requiring local model files."""
import json
from pathlib import Path

import pytest

from catan.rl.balanced_opening import qualifies
from catan.rl.evaluate import wilson


def test_recorded_confirmation() -> None:
    path = Path(__file__).resolve().parents[2] / "docs" / "balanced_opening.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    for rival in ("champion", "heuristic"):
        field = report[rival]
        assert field["field"] == ["candidate", rival, rival, rival]
        assert field["seed"] == 8_317_000_000
        table = field["table"]
        row = table["candidate"]
        assert field["games"] == row["seats"] == 600 * 4
        assert table[rival]["seats"] == 3 * field["games"]
        assert row["wins"] + table[rival]["wins"] + field["draws"] == field["games"]
        assert row["rate"] == pytest.approx(row["wins"] / field["games"])
        assert (row["low"], row["high"]) == pytest.approx(wilson(row["wins"], field["games"]))

    assert report["champion"]["table"]["candidate"]["low"] < .25
    assert report["heuristic"]["table"]["candidate"]["rate"] >= .46
    timing = report["latency_ms"]
    assert timing["seed"] == 8_317_002_400 and timing["games"] == 20
    assert timing["choices"] > 0 and 0 < timing["p95"] < 50
    assert qualifies(report) is report["passed"] is False
