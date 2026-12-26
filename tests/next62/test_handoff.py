"""Check the task 62 handoff without a checkpoint, worker processes or real boards."""
from collections.abc import Iterator
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time

import pytest

from tools import next63


@pytest.fixture
def run_dir() -> Iterator[Path]:
    # Windows sessions can have different access to pytest's shared temp root.
    with TemporaryDirectory(prefix="next62-") as directory:
        yield Path(directory)


@pytest.mark.parametrize(
    "screen_wins, match_wins, expected",
    [
        (611, None, "screen_missed"),
        (612, 2495, "match_missed"),
        (612, 2496, "release_gate"),
    ],
)
def test_pc_decision(run_dir: Path, monkeypatch: pytest.MonkeyPatch,
                     screen_wins: int, match_wins: int | None, expected: str) -> None:
    """Exercise the real fits, scoring and stage reports at both decision boundaries."""
    stages = []
    started = time()

    def collect(pool, folder, path, stage, start, count, deadline, *, lock, smoke, weights=()):
        assert not smoke
        stages.append((stage, count))
        assert deadline - started == pytest.approx(21000 if len(stages) <= 2 else 85500)
        if stage == "train":
            # A small, deterministic training set keeps the test independent of game speed.
            return [dict(x=[[0], [1], [2], [3]], winner=3)]
        assert weights
        if stage == "match":
            assert start == 2_700_000_000_000
            assert match_wins is not None
            wins = match_wins
        else:
            wins = screen_wins
        # One win on every board, then a second win on the first few boards.
        return [dict(seats=[0, 1, 2, 3], winners=[0, int(i < wins - count), 0, 0])
                for i in range(count)]

    monkeypatch.setattr(next63, "collect", collect)
    result = next63.experiment(None, run_dir, Path(), next63.FULL, {"started": started})
    assert result["outcome"] == expected
    assert result["passed"] is (expected == "release_gate")
    assert result["screen"]["wins"] == screen_wins
    assert stages[:2] == [("train", 12_000), ("screen", 600)]
    if match_wins is None:
        assert len(stages) == 2
        assert not (run_dir / "match.json").exists()
    else:
        assert stages[2:] == [("train", 48_000), ("match", 2_400)]
        report = json.loads((run_dir / "match.json").read_bytes())
        assert report["games"] == 9600
        assert report["wins"] == match_wins
