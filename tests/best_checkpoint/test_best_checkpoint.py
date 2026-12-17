from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")

from catan.engine import Game
from catan.rl.agent import NeuralBot
from catan.rl.config import Config
from catan.rl.train import train


CFG = Config(device="cpu", workers=1, games_per_worker=1, max_turns=2, hidden=8,
             epochs=1, heuristic_prob=0, eval_every=1, eval_games=4, updates=1)


@pytest.fixture
def root(monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setattr("catan.rl.train.worker_pool", ThreadPoolExecutor)
    with TemporaryDirectory(prefix="catan-best-") as directory:
        yield Path(directory)


def test_improvements_and_neural_bot(root: Path, monkeypatch: pytest.MonkeyPatch,
                                    capsys: pytest.CaptureFixture[str]) -> None:
    scores = [(0., 0.), (0., 1.), (0.25, 0.), (0.25, 0.), (0., 1.)]
    monkeypatch.setattr("catan.rl.train.evaluate", Mock(side_effect=[
        dict(heuristic_rate=h, random_rate=r) for h, r in scores
    ]))
    latest = train(replace(CFG, updates=len(scores)), "test", root=root)
    best = latest.with_name("best.pt")
    saved = torch.load(best, weights_only=True)
    assert saved["update"] == saved["best_update"] == 3
    assert saved["best_score"] == scores[2]
    assert saved.keys() == torch.load(latest, weights_only=True).keys()
    assert capsys.readouterr().out.count("New best saved") == 3

    game = Game.new(seed=33)
    legal = game.legal_actions()
    assert NeuralBot(best).act(game, legal) in legal


def test_resume_keeps_best_across_worse_results(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("catan.rl.train.evaluate", Mock(side_effect=[
        dict(heuristic_rate=h, random_rate=r) for h, r in [(0.5, 0.5), (0., 0.), (0.5, 0.25)]
    ]))
    latest = train(replace(CFG, updates=2), "test", root=root)
    best = latest.with_name("best.pt")
    original = best.read_bytes()
    train(replace(CFG, updates=3), "test", resume=True, root=root)
    assert best.read_bytes() == original
    resumed = torch.load(latest, weights_only=True)
    assert resumed["update"] == 3
    assert resumed["best_update"] == 1
    assert resumed["best_score"] == (0.5, 0.5)


def test_first_evaluation_after_resume_without_best(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    latest = train(replace(CFG, eval_every=0), "test", root=root)
    best = latest.with_name("best.pt")
    assert not best.exists()
    monkeypatch.setattr("catan.rl.train.evaluate", Mock(return_value={
        "heuristic_games": 0, "random_rate": 0.,
    }))
    train(replace(CFG, updates=2), "test", resume=True, root=root)
    assert torch.load(best, weights_only=True)["update"] == 2
