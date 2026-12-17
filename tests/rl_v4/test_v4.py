import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from random import Random

import numpy as np
import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

from catan.bots import HeuristicBot
from catan.engine import Game, Phase
from catan.rl import tree, v4
from catan.rl.agent import NeuralBot
from catan.rl.encode import TO_ENGINE, decision
from catan.rl.evaluate import wilson
from catan.rl.league import Player, match
from catan.rl.model import PolicyValue
from catan.rl.search import SearchBot, SearchConfig, determinize

ROOT = Path(__file__).resolve().parents[2]


def _fixture(path: Path, residual: bool) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    model = PolicyValue(32, int(residual))
    torch.save(dict(model=model.state_dict(), hidden=model.hidden, arch=model.arch,
                    search=asdict(SearchConfig()) if residual else None), path)
    return path


@pytest.mark.parametrize("name", ["full-v1", "v2a", "v3a"])
def test_legacy(name: str, tmp_path: Path) -> None:
    path = ROOT / "checkpoints" / name / "best.pt"
    if not path.exists():
        path = _fixture(tmp_path / "legacy.pt", name == "v3a")
    bot = NeuralBot(path)
    assert bool(bot.planner) == (name == "v3a")
    if bot.planner:
        assert bot.planner.config.worlds == 0
    game = Game.new(seed=31)
    moves = game.legal_actions()
    action = bot.act(game, moves)
    assert action in moves and action == bot.act(game, moves)


def test_public_search(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = SearchConfig(worlds=2, simulations=3)
    bot = SearchBot(PolicyValue(32, 1).cpu_weights(), cfg)
    batches = []
    predict = tree.predict

    def count(weights, x, masks):
        batches.append(len(x))
        return predict(weights, x, masks)

    monkeypatch.setattr(tree, "predict", count)
    game = Game.new(seed=151)
    phases = set()
    while not game.is_over:
        p, moves = game.current_player, game.legal_actions()
        if len(moves) > 1:
            view = game.state.public_view(p)
            phases.add(view.phase)
            batches.clear()
            result = tree.plan(bot, view, moves)
            assert len(batches) <= 2 and max(batches) <= 2 * cfg.worlds * cfg.simulations
            assert result.action in moves
            assert result.target.sum() == pytest.approx(1)
            assert np.all(result.target >= 0) and not result.target[~result.mask].any()
            assert result.target[np.where(TO_ENGINE[p] == result.action)[0][0]] == result.target.max()
            np.testing.assert_array_equal(result.mask, decision(game)[1])
            # Replace all unobservables, including the future random stream.
            other = determinize(view, Random(999))
            assert other.state.public_view(p) == view
            assert other.state.rng.getstate() != game.state.rng.getstate()
            assert result.action == bot.act(other, moves) == bot.act(game, moves)
            np.testing.assert_array_equal(result.target, tree.plan(bot, other.state.public_view(p), moves).target)
        game.step(HeuristicBot().act(game, moves))
    assert {Phase.MAIN, Phase.ROBBER, Phase.SETUP_SETTLEMENT} <= phases


def test_league_and_gate() -> None:
    players = {k: Player() for k in "abcd"}
    with ThreadPoolExecutor(2) as pool:
        for names in ("abbb", "aabb", "abcd"):
            results = match(pool, 2, players, list(names), 8, 100)
            for name, row in results["table"].items():
                assert row["wins"] == names.count(name) * 2
                assert row["low"] < row["rate"] == .25 < row["high"]
    report = {"table": {"candidate": {"low": .25, "rate": .32}}}
    assert not v4.passed(report)
    report["table"]["candidate"]["low"] += .001
    assert v4.passed(report)
    assert not v4.qualified(dict(v3a=report, heuristic=report))
    cfg = dict(hours=1, generations=10, gate_games=800, final_games=2000)
    rows = [dict(gate_seconds=10, seconds=100)]
    assert not v4.stop(cfg, rows, 100)
    assert v4.stop(cfg, rows, 3400)
    assert v4.stop(cfg, rows * 10, 100)


def test_smoke_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = yaml.safe_load((ROOT / "configs/smoke_v4.yaml").read_text())
    for name in ("v2a", "v3a"):
        _fixture(tmp_path / "checkpoints" / name / "best.pt", name == "v3a")
    logs = tmp_path / "runs/local"
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            raise InterruptedError()
        patch.setattr(v4, "match", fail)
        with pytest.raises(InterruptedError):
            v4.pipeline(cfg, "local", tmp_path)
    trained = (logs / "gen-1.pt").stat().st_mtime_ns
    summary = v4.pipeline(cfg, "local", tmp_path)
    assert (logs / "gen-1.pt").stat().st_mtime_ns == trained
    assert not summary["published"] and not (tmp_path / "checkpoints/local").exists()
    assert summary["confirmation"]["v3a"]["seed"] != summary["selection"][str(summary["selected"])]["v3a"]["seed"]
    with (logs / "generations.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 and int(rows[1]["examples"]) == sum(int(r["decisions"]) for r in rows)
    assert v4.pipeline(cfg, "local", tmp_path) == summary
    with pytest.raises(ValueError):
        v4.pipeline(dict(cfg, workers=1), "local", tmp_path)
    with pytest.raises(ValueError):
        v4.pipeline(cfg, "v3a", tmp_path)
    with pytest.raises(ValueError):
        v4.pipeline(dict(cfg, publish=True), "unvalidated", tmp_path)


@pytest.mark.parametrize("confirm_wins", [480, 640])
def test_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, confirm_wins: int) -> None:
    serving = SearchConfig(worlds=2)
    directory = tmp_path / "publish"
    state = dict(rows=[dict(generation=i, accepted=True) for i in range(1, 5)], elapsed=100)
    calls = []

    def scripted(pool, workers, players, field, games, seed):
        assert not directory.exists()
        calls.append(seed)
        wins = (640 if seed == v4.SELECT else confirm_wins) if field[1] == "v3a" else 960
        low, high = wilson(wins, games)
        return dict(table=dict(candidate=dict(rate=wins / games, low=low, high=high)))

    monkeypatch.setattr(v4, "match", scripted)
    model = PolicyValue(32)
    torch.save(dict(hidden=32, model=model.state_dict(), search=asdict(serving)), tmp_path / "gen-2.pt")
    cfg = dict(publish=True, workers=1, final_games=2000)
    with ThreadPoolExecutor(1) as pool:
        summary = v4._final(pool, cfg, tmp_path, {}, state, directory, serving)
    assert calls == [v4.SELECT] * 6 + [v4.CONFIRM] * 2
    assert summary["published"] == (confirm_wins == 640)
    assert (directory / "best.pt").exists() == summary["published"]
    if summary["published"]:
        assert v4._read(directory / "best.json") == summary
        bot = NeuralBot(directory / "best.pt")
        game = Game.new(seed=5)
        assert bot.planner.config == serving
        assert bot.act(game, game.legal_actions()) in game.legal_actions()
