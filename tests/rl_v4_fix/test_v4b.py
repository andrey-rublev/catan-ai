"""Check the production and CPU presets against the measured v4b budgets."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import yaml

from catan.rl import serving, v4
from catan.rl.evaluate import wilson
from catan.rl.league import Player
from catan.rl.search import SearchConfig

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def preset(name: str) -> dict:
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


def test_production_uses_audited_teacher_and_limits_drift() -> None:
    cfg = preset("v4.yaml")
    audited = SearchConfig(draft=True, samples=5, top_k=3, seed=7301)
    assert SearchConfig(**cfg["serving"]) == audited
    assert SearchConfig(**cfg["sampling"]["search"]) == audited
    assert cfg["sampling"]["noise"] == cfg["sampling"]["explore"] == 0
    assert 0 < cfg["validation_shards"] * cfg["sampling"]["shard"] < cfg["sampling"]["games"]
    assert cfg["training"]["kl_weight"] > 0
    assert 0 < cfg["training"]["max_kl"] <= 0.01


def test_all_training_and_evaluation_seed_ranges_are_disjoint() -> None:
    ranges = []
    for name in ("v4.yaml", "mini_v4.yaml"):
        cfg = preset(name)
        for n in range(1, cfg["generations"] + 1):
            start = v4._seed(cfg, v4.TRAIN, n)
            ranges.append((start, start + cfg["sampling"]["games"]))
            for base, key in ((v4.PRE, "pre_games"), (v4.RAW, "raw_games"), (v4.GATE, "gate_games")):
                start = v4._seed(cfg, base, n)
                # League matches rotate the four seats on each board.
                ranges.append((start, start + cfg[key] // 4))
        for base in (v4.SELECT, v4.CONFIRM):
            start = v4._seed(cfg, base)
            ranges.append((start, start + cfg["final_games"] // 4))
    ranges.sort()
    assert all(end <= following for (_, end), (following, _) in zip(ranges, ranges[1:]))


@pytest.mark.parametrize("screen,full,accepted", [(29, None, False), (30, 641, False), (30, 642, True)])
def test_production_gate_boundaries(monkeypatch: pytest.MonkeyPatch,
                                    screen: int, full: int | None, accepted: bool) -> None:
    cfg = preset("v4.yaml")
    calls = []

    def match(pool, workers, players, field, games, seed):
        calls.append(games)
        wins = {160: screen, 400: 100, 2400: full}[games]
        assert wins is not None
        low, high = wilson(wins, games)
        row = dict(wins=wins, rate=wins / games, low=low, high=high)
        return dict(seed=seed, seconds=1, table=dict(candidate=row))

    monkeypatch.setattr(v4, "match", match)
    candidate = Player(Path("candidate.npz"), SearchConfig(**cfg["serving"]))
    champion = Player(Path("v3a.npz"), SearchConfig())
    with TemporaryDirectory() as logs, ThreadPoolExecutor(1) as pool:
        result = v4.gate_candidate(pool, cfg, Path(logs), 1, candidate, champion)
    assert calls == ([160, 400] if full is None else [160, 400, 2400])
    assert result["skipped"] is (full is None)
    assert result["accepted"] is accepted
    assert result["wins"] == full and result["raw_wins"] == 100


@pytest.mark.parametrize("metric", ["mean", "p95", "maximum"])
def test_serving_limits_are_independent(metric: str) -> None:
    timings = dict(mean=150, p95=400, maximum=2000)
    assert serving.within_budget(timings)
    timings[metric] += 0.01
    assert not serving.within_budget(timings)
