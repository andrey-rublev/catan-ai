"""Recompute the selection and gate from the saved Task 20 counts."""
import json
from pathlib import Path

import pytest

from catan.rl import combined_search as audit
from catan.rl.evaluate import wilson


def check_field(field: dict, rival: str, boards: int, seed: int) -> None:
    n = boards * 4
    candidate = field["table"]["candidate"]
    opponent = field["table"][rival]
    assert field["seed"] == seed and field["field"] == ["candidate"] + [rival] * 3
    assert not field.get("player_trades") and not field.get("mixed")
    assert field["games"] == candidate["seats"] == n
    assert opponent["seats"] == n * 3
    assert candidate["wins"] + opponent["wins"] + field["draws"] == n
    assert candidate["rate"] == pytest.approx(candidate["wins"] / n)
    assert (candidate["low"], candidate["high"]) == pytest.approx(wilson(candidate["wins"], n))


def test_frozen_selection_and_gate() -> None:
    docs = Path(__file__).resolve().parents[2] / "docs"
    report = json.loads((docs / "combined_search.json").read_text(encoding="utf-8"))
    frozen = json.loads((docs / "combined_search_frozen.json").read_text(encoding="utf-8"))
    assert frozen == {key: report[key] for key in ("screen", "selected", "search", "champion_sha256")}
    assert frozen["champion_sha256"] == "f8040bd9cbbd9adbb0750d35b003c641270eec347acaf20b309ad4b36ed20ac4"
    assert audit.select(frozen["screen"]) == frozen["selected"]
    for row in frozen["screen"].values():
        check_field(row, "champion", 80, 8_921_000_000)
    for rival in ("champion", "heuristic"):
        check_field(report[rival], rival, 600, 9_000_000_000)
    timing = report["latency_ms"]
    assert timing["seed"] == 9_000_002_400 and timing["games"] == 20
    assert timing["choices"] > 0 and 0 < timing["p95"] <= timing["maximum"]
    gate = (report["champion"]["table"]["candidate"]["low"] > .25
            and report["heuristic"]["table"]["candidate"]["rate"] >= .46
            and timing["p95"] < 50)
    assert audit.passed(report) is report["passed"] is gate
