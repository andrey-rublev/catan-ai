import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

from catan.engine import Game
from catan.rl import expert, serving, v4
from catan.rl.encode import TO_ENGINE, decision
from catan.rl.evaluate import wilson
from catan.rl.league import Player
from catan.rl.model import PolicyValue, load_model
from catan.rl.search import SearchBot, SearchConfig


def test_masked_forward_kl() -> None:
    mask = torch.tensor([[True, False, True]])
    teacher = torch.tensor([[1., -torch.inf, 3.]], requires_grad=True)
    logits = torch.tensor([[0., 100., 0.]], requires_grad=True)
    target = torch.tensor([[1., 0., 0.]])
    ce, kl = expert.anchored_loss(logits, target, mask, teacher)
    p = teacher.detach().softmax(-1)[mask]
    assert kl.item() == pytest.approx(float((p * (p / .5).log()).sum()))
    assert ce.item() == pytest.approx(np.log(2))
    assert expert.anchored_loss(teacher, target, mask, teacher)[1].item() == 0
    (ce + kl * 3).backward()
    assert teacher.grad is None
    assert logits.grad[0, 1] == 0 and torch.isfinite(logits.grad).all()


def test_rollout_targets() -> None:
    cfg = yaml.safe_load(Path("configs/v4.yaml").read_text())
    search = SearchConfig(**cfg["sampling"]["search"])
    assert search == SearchConfig(**cfg["serving"])
    assert not search.worlds and search.samples > SearchConfig().samples
    with pytest.raises(ValueError):
        expert.Sampling(4, 2, .25, .12, 0, search)
    bot = SearchBot(PolicyValue(16).cpu_weights(), search)
    rng = np.random.default_rng(3)
    game = Game.new(seed=22, max_turns=30)
    seats = set()
    while not game.is_over:
        moves = game.legal_actions()
        p = game.current_player
        action = bot.act(game, moves)
        if len(moves) > 1:
            choice = expert.teach(bot, game, moves, 0, rng)
            assert choice.action == action == TO_ENGINE[p, choice.target.argmax()]
            np.testing.assert_array_equal(choice.mask, decision(game)[1])
            assert choice.target.sum() == choice.target.max() == 1
            seats.add(p)
        game.step(action)
    assert seats == set(range(4))


def test_validation_rollback(tmp_path: Path) -> None:
    model = PolicyValue(16)
    source, output = tmp_path / "base.pt", tmp_path / "result.pt"
    torch.save(dict(model=model.state_dict(), hidden=16), source)
    for i in (1, 2):
        d = tmp_path / f"play-{i}"
        d.mkdir()
        for j in (0, 1):
            x, mask = decision(Game.new(seed=10 * i + j))
            target = np.zeros_like(mask, dtype=np.float32)
            target[np.flatnonzero(mask)[0]] = 1
            np.savez(d / f"{j}.npz", obs=x[None], mask=mask[None], target=target[None],
                     outcome=np.ones(1, np.float32))
    shards, validation = v4.split_replay(tmp_path, 2, 2, 1)
    assert len(shards) == 2 and all(p.stem == "0" for p in shards)
    assert validation == (tmp_path / "play-2/1.npz",)
    stats = expert.learn(source, output, shards, 2, "cpu", SearchConfig(), epochs=3, batch=2,
                         lr=.001, value_weight=1, kl_weight=1, validation=validation, max_kl=0.)
    assert stats["last_kl"] > 0 and stats["val_kl"] == stats["best_epoch"] == 0
    assert stats["examples"] == 2
    for a, b in zip(model.parameters(), load_model(output).parameters()):
        assert torch.equal(a, b)


@pytest.mark.parametrize("turns", [1, 500])
def test_terminal_labels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, turns: int) -> None:
    game = Game.new(seed=73, max_turns=turns)
    monkeypatch.setattr(Game, "new", lambda seed: game)
    weights = tmp_path / "model.npz"
    np.savez(weights, **PolicyValue(16).cpu_weights())
    search = SearchConfig(samples=1, top_k=1)
    cfg = expert.Sampling(1, 1, 0, 0, 0, search)
    path = tmp_path / "data.npz"
    expert._shard(path, range(1), Player(weights, search), (), cfg)
    assert game.is_over and (game.winner is None) == (turns == 1)
    with np.load(path) as data:
        expected = (data["seat"] == game.winner if game.winner is not None
                    else np.zeros(len(data["seat"]), dtype=bool))
        np.testing.assert_array_equal(data["outcome"], expected)


@pytest.mark.parametrize("pre_wins,skip", [(20, True), (40, False), (60, False)])
def test_pre_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pre_wins: int, skip: bool) -> None:
    cfg = dict(publish=True, workers=1, gate_games=800, pre_games=160, raw_games=320)
    players = [Player(Path("new"), SearchConfig(samples=5)), Player(Path("base"), SearchConfig())]
    calls = []

    def scripted(pool, workers, field, names, games, seed):
        calls.append(seed)
        assert names == ["candidate"] + ["champion"] * 3
        if games == 320:
            assert list(field.values()) == [Player(p.weights) for p in players]
        else:
            assert list(field.values()) == players
        wins = {160: pre_wins, 320: 80, 800: 240}[games]
        low, high = wilson(wins, games)
        return dict(seed=seed, seconds=1, table=dict(candidate=dict(
            wins=wins, rate=wins / games, low=low, high=high)))

    monkeypatch.setattr(v4, "match", scripted)
    with ThreadPoolExecutor(1) as pool:
        row = v4.gate_candidate(pool, cfg, tmp_path, 1, *players)
        assert row == v4.gate_candidate(pool, cfg, tmp_path, 1, *players)
    assert row["skipped"] == skip and row["accepted"] != skip
    assert (row["wins"] is None) == skip and row["raw_rate"] == .25
    assert len(calls) == len(set(calls)) == 3 - skip
    assert not set(calls).intersection({v4._seed(cfg, v4.TRAIN, 1), v4.SELECT, v4.CONFIRM})


def test_plus_publication(tmp_path: Path) -> None:
    source = tmp_path / "checkpoints/v3a/best.pt"
    source.parent.mkdir(parents=True)
    model = PolicyValue(32, 1)
    torch.save(dict(hidden=32, arch=model.arch, model=model.state_dict(),
                    search=asdict(SearchConfig())), source)
    preset = SearchConfig(samples=5, draft=True)
    stats = dict(games=1000, table=dict(candidate=dict(low=.25)))
    report = dict(search=asdict(preset), sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  latency_ms=dict(mean=100, p95=400, maximum=2000), v3a=stats, heuristic=dict(games=1000))
    assert not serving.publish_plus(tmp_path, report)
    stats["table"]["candidate"]["low"] = .251
    report["latency_ms"]["maximum"] += 1
    assert not serving.publish_plus(tmp_path, report)
    report["latency_ms"]["maximum"] -= 1
    report["heuristic"]["games"] = 996
    assert not serving.publish_plus(tmp_path, report)
    report["heuristic"]["games"] = 1000
    assert serving.publish_plus(tmp_path, report)
    plus = load_model(tmp_path / "checkpoints/v3a-plus/best.pt")
    assert plus.search == preset and load_model(source).search == SearchConfig()
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), plus.parameters()))
    with pytest.raises(FileExistsError):
        serving.publish_plus(tmp_path, report)
