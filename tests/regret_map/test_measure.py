"""Fixed-target collection and source-level inference, without playing matches."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tools import regret_map as run
from tools import regret_map_analysis as stats
import numpy as np

SEED = 2_899_001_000_000


def fixture(i: int, base: int, deadline: float) -> dict:
    rows = []
    for key, limit in run.quotas(i).items():
        for j in range(limit):
            seat = j % 4
            first = base + 2_000_000 + i * 256 + 16 * len(rows)
            rows.append(dict(kind=key, index=j, seat=seat, turn=5, first=first,
                             usual=1, other=3, winners=[[None, seat]] * 4))
    return dict(seed=base + i, counts={k: [1] * 4 for k in run.SLOTS}, decisions=rows)


def test_stopped_run_resumes_identically_and_requires_all_blocks(tmp_path, monkeypatch) -> None:
    a, b = tmp_path / "broken", tmp_path / "control"
    calls = []
    monkeypatch.setattr(run, "fingerprint", lambda pilot: {"fixed": True})
    monkeypatch.setattr(stats, "fingerprint", run.fingerprint)

    def interrupted(i: int, base: int, deadline: float) -> dict:
        calls.append(i)
        if len(calls) == 3:
            (a / "blocks" / f"{i:06}.tmp").write_text("{")
            raise InterruptedError
        return fixture(i, base, deadline)

    def collect(path: Path) -> None:
        run.collect(path, 1, 1, 1, False, executor=ThreadPoolExecutor)

    monkeypatch.setattr(run, "source", interrupted)
    with pytest.raises(InterruptedError):
        collect(a)
    with pytest.raises(RuntimeError, match="Unfinished"):
        stats.load(a, False)
    collect(a)
    assert sorted(calls) == [0, 1, 2, 2, 3, 4]
    collect(b)
    for path in b.rglob("*.json"):
        if path.name != "clock.json":
            assert path.read_bytes() == (a / path.relative_to(b)).read_bytes()
    assert len(stats.load(a, False)[1]) == 5
    with pytest.raises(RuntimeError, match="Wrong run type"):
        stats.load(a, True)
    block = a / "blocks/000000.json"
    bad = run.read(block)
    bad["decisions"][0]["winners"].pop()
    run.save(block, bad)
    with pytest.raises(ValueError, match="Invalid sample"):
        stats.load(a, False)
    block.rename(block.with_suffix(".partial"))
    with pytest.raises(RuntimeError, match="Incomplete"):
        stats.load(a, False)
    monkeypatch.setattr(run, "fingerprint", lambda pilot: {"fixed": False})
    with pytest.raises(RuntimeError, match="Frozen inputs"):
        collect(a)


def test_detect_change_during_a_block(tmp_path, monkeypatch) -> None:
    version = {"file": "old"}
    monkeypatch.setattr(run, "fingerprint", lambda pilot: version.copy())

    def change(*args) -> dict:
        version["file"] = "new"
        return fixture(*args)

    monkeypatch.setattr(run, "source", change)
    with pytest.raises(RuntimeError, match="Frozen inputs"):
        run.collect(tmp_path, 1, 1, 1, False, executor=ThreadPoolExecutor)
    assert not list((tmp_path / "blocks").glob("*.json"))
    assert not (tmp_path / "complete.json").exists()


def test_known_gain_and_noise() -> None:
    rng = np.random.default_rng(SEED)
    games = []
    for i in range(1000):
        rows = []
        for k in run.SLOTS:
            # 1 in 50 positions always gains a win, otherwise ties. All
            # other kinds have independent symmetric noise on every deal.
            d = ([int(i % 50 == 0)] * 4 if k == "first" else
                 rng.choice([-1, 0, 1], 4, p=[.1, .8, .1]))
            rows.append(dict(kind=k, seat=0, winners=[(0 if x < 0 else 1, 0 if x > 0 else 1)
                                                     for x in d]))
        games.append(dict(counts={k: [1] * 4 for k in run.SLOTS}, decisions=rows))
    report = stats.summarize(games, SEED + 1, 3000)
    assert report["tail"] == .025 / 9
    assert [k for k, r in report["rows"].items() if r["build"]] == ["first"]
    planted = report["rows"]["first"]
    assert planted["per100_games"][0] == planted["per100_decisions"][0] == 2
    assert planted["per100_games"][1] > 0
    assert planted["both_pct"][0] == 2
    for k, row in report["rows"].items():
        if k != "first":
            assert row["per100_games"][1] <= 0 <= row["per100_games"][2]


def test_weights_and_whole_game_bootstrap() -> None:
    def game(count, win):
        rows = [dict(kind=k, seat=0, winners=[(None, 0 if win else 1)] * 4)
                for k in run.SLOTS for _ in range(2)]
        return dict(counts={k: [count] * 4 for k in run.SLOTS}, decisions=rows)

    data = np.stack([stats.totals(game(1, True))] * 5 + [stats.totals(game(3, False))] * 5)
    freq, _, both, repeat, per, scaled = stats.metrics(data.sum(0), 10)[0]
    assert (freq, both, repeat, per, scaled) == (2, 25, 100, 25, 50)
    boot = stats.resample(data, SEED + 2, 200)
    assert np.array_equal(boot[:, 0], boot[:, 1], equal_nan=True)
    # Drawing a whole game moves both decisions and all rows together.
    steps = boot[:, 0, -1] / 10
    np.testing.assert_allclose(steps, np.rint(steps))
    assert np.ptp(steps) >= 5


def test_reciprocal_scoring_and_thresholds() -> None:
    assert stats.score([1, 1, -1, -1]) == (.5, 0, -.5)
    assert stats.score([0, 0, 1, 0]) == (.5, 0, 0)
    assert stats.score([1, 1, 0, 1]) == (1, 1, .75)
    assert stats.score([0, 1, 1, 1]) == (1, 1, .75)
    assert stats.worth_building(1.5, .01)
    assert not stats.worth_building(1.4999, .01)
    assert not stats.worth_building(2, 0)
    assert all(sum(run.quotas(i)[k] for i in range(5)) == n for k, n in run.SLOTS.items())
    assert max(sum(run.quotas(i).values()) for i in range(5)) * run.DEALS <= 64
