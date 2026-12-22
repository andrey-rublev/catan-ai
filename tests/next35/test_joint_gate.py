from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import pytest
import torch

from catan.rl import joint_audit as audit, joint_search as design
from catan.rl.joint_league import advance, eligible, select, summarize
from catan.rl.model import PolicyValue, load_model


def latency(seed: int) -> dict:
    return dict(seed=seed, choices=999, p95=49.99, first_p95=599., first=[599.]*20, games=20)


@pytest.fixture
def report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    src = tmp_path / "base.pt"
    torch.save(dict(hidden=8, model=PolicyValue(8).state_dict(), search=asdict(audit.BASE)), src)
    monkeypatch.setattr(design, "SOURCE", src)
    monkeypatch.setattr(audit, "SOURCE", src)
    monkeypatch.setattr(audit, "DESTINATION", tmp_path / "published")
    rows = {k: dict(search=asdict(cfg), latency_ms=latency(design.TIMER_SEED))
            for k, cfg in (design.CONTROLS | design.latin()).items()}
    rows["pair"]["latency_ms"]["p95"] = 50
    rows["triple"]["latency_ms"].update(first=[600.]*20, first_p95=600.)
    active = list(eligible(rows))
    assert active[:2] == ["fast_pair", "fast_triple"]
    trace = []
    for count in design.BOARDS:
        stage = dict(seed=design.SCREEN_SEED, baseline=count, games=4*count,
                     results={k: dict(wins=count, gained=0, lost=0, draws=0) for k in active})
        trace.append(stage)
        active = advance(active, stage, count)

    def field(name: str, wins: int) -> dict:
        return dict(seed=audit.SEED, games=2400, field=["candidate"] + [name]*3,
                    table=dict(candidate=dict(wins=wins, seats=2400)))

    return dict(**audit.digests(), rows=rows, trace=trace, selected=active[0],
                search=rows[active[0]]["search"], champion=field("champion", 642),
                heuristic=field("heuristic", 1104), latency_ms=latency(audit.SEED+2400))


def test_halving_and_fallback(report: dict) -> None:
    assert [len(s["results"]) for s in report["trace"]] == [14, 8, 5, 4]
    assert select(report) == "fast_pair"
    final = report["trace"][-1]["results"]
    final["L01"].update(wins=172, gained=12)
    final["fast_triple"].update(wins=162, gained=2)
    assert select(report) == "fast_triple"  # 12/640 misses the two point cutoff
    final["L01"].update(wins=173, gained=13)
    assert select(report) == "L01"
    assert not audit.passed(report)
    report["trace"][0]["seed"] += 1
    with pytest.raises(ValueError):
        select(report)


def test_boundaries_and_frozen_input(report: dict) -> None:
    assert audit.passed(report)
    for key in ("champion", "heuristic"):
        field = report[key]
        for change in (dict(seed=1), dict(games=2396), dict(player_trades=True), dict(mixed=True)):
            assert not audit.passed(report | {key: field | change})
        row = field["table"]["candidate"]
        row["wins"] -= 1
        assert not audit.passed(report)
        row["wins"] += 1
    for change in (dict(first=[600.]*20, first_p95=600.), dict(p95=50), dict(seed=42)):
        assert not audit.passed(report | dict(latency_ms=report["latency_ms"] | change))
    for key in ("selected", "search", "planner_sha256", "champion_sha256"):
        assert not audit.passed(report | {key: "different"})
    report["rows"]["fast_pair"]["search"]["samples"] += 1
    assert not audit.passed(report)


def test_publication_is_exclusive(report: dict, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        audit.install(report | dict(trace=[]))
    assert not audit.DESTINATION.exists()
    audit.install(report)
    candidate = load_model(audit.DESTINATION / "best.pt")
    assert candidate.search == design.CONTROLS["fast_pair"]
    original = load_model(audit.SOURCE)
    assert all(torch.equal(a, b) for a, b in zip(original.parameters(), candidate.parameters()))
    with pytest.raises(FileExistsError):
        audit.install(report)
    (tmp_path / "screen").mkdir()
    (tmp_path / "screen/frozen.json").write_text(json.dumps(report), encoding="utf8")
    (tmp_path / "confirmation").mkdir()
    with pytest.raises(FileExistsError):
        audit.confirm(tmp_path, 1, False)


def test_recorded_confirmation() -> None:
    docs = Path(__file__).resolve().parents[2] / "docs"
    frozen = (docs / "joint_search_frozen.json").read_text(encoding="utf8")
    report = json.loads((docs / "joint_search.json").read_text(encoding="utf8"))
    original = json.loads(frozen)
    assert original == {k: report[k] for k in original}
    # Git may normalize the Windows line endings on checkout.
    assert report["frozen_sha256"] in {
        sha256(frozen.replace("\n", newline).encode()).hexdigest() for newline in ("\n", "\r\n")
    }
    assert select(original) == report["selected"] == "fast_pair"
    assert report["search"] == asdict(design.CONTROLS["fast_pair"])
    assert [len(stage["results"]) for stage in report["trace"]] == [13, 7, 4, 3]
    final = report["trace"][-1]
    assert max(row["wins"] for row in final["results"].values()) == 169
    assert final["results"]["fast_pair"]["wins"] == final["baseline"] == 160
    for name in ("champion", "heuristic"):
        field = report[name]
        row = field["table"]["candidate"]
        assert field["seed"] == 9_600_000_000
        assert field["games"] == row["seats"] == 2400
        assert row["rate"] == row["wins"] / 2400
        assert (row["low"], row["high"]) == pytest.approx(audit.wilson(row["wins"], 2400))
    head = report["champion"]
    boards = json.loads((docs / "joint_search_boards.json").read_text(encoding="utf8"))
    paired = summarize([dict(seed=seed, baseline=before, winners={"candidate": winners})
                        for seed, before, *winners in boards], ["candidate"], audit.SEED)
    assert paired["games"] == head["games"] and paired["baseline"] == head["baseline"]
    assert paired["results"]["candidate"] == dict(
        wins=613, gained=head["gained"], lost=head["lost"], draws=head["draws"])
    assert head["baseline"] + head["gained"] - head["lost"] == 613
    assert head["table"]["candidate"]["wins"] == 613
    assert audit.valid_timing(report["latency_ms"], audit.SEED + 2400)
    assert not audit.qualifies(report, design.CONTROLS["fast_pair"])
    assert report["passed"] is False
