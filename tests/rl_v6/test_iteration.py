import csv
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from catan.engine import ACTION_SPACE_SIZE, Game, Phase
from catan.rl import v6
from catan.rl.encode import TO_ENGINE, decision
from catan.rl.model import PolicyValue, load_model
from catan.rl.search import SearchBot, SearchConfig
from catan.rl.v6_play import outcomes
from catan.rl.v6_search import choose, distribution
from catan.rl.v6_train import batches, policy_loss, replay_paths, warm_start


def test_targets_and_loss() -> None:
    target = distribution(2, [231, 232], np.array([0., np.log(3)]), 1.)
    absolute = np.zeros(ACTION_SPACE_SIZE)
    absolute[[231, 232]] = [.25, .75]
    np.testing.assert_allclose(target, absolute[TO_ENGINE[2]])
    wins, gaps = outcomes(np.array([0, 2, 3, 2]), 2, [5, 8, 10, 4])
    np.testing.assert_array_equal(wins, [0, 1, 0, 1])
    np.testing.assert_allclose(gaps, [-.5, .2, -.6, .2])
    assert not outcomes(np.arange(4), None, [7] * 4)[0].any()
    logits = torch.tensor([[0., 0., -torch.inf], [1., 2., -torch.inf]], requires_grad=True)
    targets = torch.tensor([[.25, .75, 0.], [1., 0., 0.]])
    searched = torch.tensor([True, False])
    loss = policy_loss(logits, targets, searched)
    assert loss.item() == pytest.approx(np.log(2))
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[.25, -.25, 0.], [0., 0., 0.]]))
    assert policy_loss(logits, targets, ~torch.ones_like(searched)).item() == 0.


@pytest.mark.parametrize("width,depth", [(16, 4), (16, 6), (23, 4), (32, 5)])
def test_warm_start(width, depth) -> None:
    torch.manual_seed(50)
    source = PolicyValue(16, 4)
    model = warm_start(source, width, depth)
    x, mask = decision(Game.new(seed=111))
    obs = torch.cat([torch.from_numpy(x)[None], torch.randn(5, len(x))])
    mask = torch.from_numpy(mask).expand(len(obs), -1)
    for actual, expected in zip(model(obs, mask), source(obs, mask)):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
    with pytest.raises(ValueError):
        warm_start(source, width=15)


@pytest.mark.parametrize("combined", [False, True])
def test_scored_teacher_matches_serving(combined) -> None:
    torch.manual_seed(12)
    bot = SearchBot(PolicyValue(16, 2).cpu_weights(),
                    SearchConfig(draft=True, forecast=True, samples=1, adaptive=combined,
                                 balanced_opening=combined, endgame=combined))
    game = Game.new(seed=13)
    soft = set()
    while not game.is_over:
        moves = game.legal_actions()
        if len(moves) == 1:
            game.step(moves[0])
            continue
        row = choose(bot, game, moves, True)
        assert bot.act(game, moves) == row.action
        x, mask = decision(game)
        np.testing.assert_array_equal(row.x, x)
        np.testing.assert_array_equal(row.mask, mask)
        assert row.target.sum() == pytest.approx(1.)
        assert not row.target[~mask].any()
        if np.count_nonzero(row.target) > 1:
            soft.add(game.state.phase)
        game.step(row.action)
    assert {Phase.SETUP_SETTLEMENT, Phase.MAIN} <= soft


def test_buffer(tmp_path) -> None:
    from random import Random

    for n in (1, 2, 3):
        folder = tmp_path / str(n) / "replay"
        folder.mkdir(parents=True)
        np.savez(folder / "000000.npz", obs=np.array([[n]], np.float16),
                 mask=np.packbits(np.ones((1, ACTION_SPACE_SIZE), bool), axis=1))
    paths = replay_paths(tmp_path, 3, 2)
    rows, = batches(paths, Random(0), 3, "cpu")
    assert sorted(rows["obs"].flatten().tolist()) == [2, 3]
    assert rows["mask"].shape == (2, ACTION_SPACE_SIZE)
    v6._expire(tmp_path, 1)
    assert not (tmp_path / "1" / "replay").exists()
    with pytest.raises(FileNotFoundError):
        replay_paths(tmp_path, 3, 3)


def test_gate_boundary(monkeypatch) -> None:
    cfg = v6.Settings()
    candidate = v6.Player()
    for wins in (641, 642):
        def match(pool, workers, players, field, games, seed, **kwargs):
            if kwargs.get("mixed"):
                assert games == 400
                return {"games": games}
            assert field == ["candidate"] + ["champion"] * 3 and games == 2400
            return {"table": {"candidate": {"wins": wins}}}

        monkeypatch.setattr(v6, "match", match)
        report = v6.gate(None, cfg, candidate, candidate, 1)
        assert report["accepted"] == (wins == 642)
        assert report["styles"]["games"] == 400
    with pytest.raises(ValueError):
        replace(cfg, gate_games=5)


def test_resume_and_logs(tmp_path, monkeypatch) -> None:
    source = tmp_path / "checkpoints" / "tiny" / "best.pt"
    source.parent.mkdir(parents=True)
    model = PolicyValue(16, 1)
    search = SearchConfig(draft=True, samples=1)
    torch.save(dict(model=model.state_dict(), hidden=16, arch=model.arch,
                    search=asdict(search)), source)
    cfg = v6.Settings(champion="tiny", device="cpu", workers=1, generations=2, games=1,
                      gate_games=4, style_games=4, fraction=0., batch=128, replay=1,
                      width=24, blocks=2)
    monkeypatch.setattr(v6, "worker_pool", ThreadPoolExecutor)
    log = tmp_path / "runs" / "test"
    calls = []

    def gate(pool, settings, candidate, champion, n):
        assert candidate.search == champion.search == search
        calls.append(n)
        if n == 2:
            assert champion.weights == log / "1" / "candidate.npz"
            if len(calls) == 2:
                raise InterruptedError
        return dict(accepted=n == 1, wins=4 if n == 1 else 0, styles={"games": 4})

    monkeypatch.setattr(v6, "gate", gate)
    with pytest.raises(InterruptedError):
        v6.pipeline(cfg, "test", tmp_path)
    assert not (log / "summary.json").exists()
    csv_path = log / "generations.csv"
    csv_path.write_text("partial")
    result = v6.pipeline(cfg, "test", tmp_path)
    assert result == json.loads((log / "summary.json").read_text())
    assert result["accepted"] == [1] and result["generations"] == 2
    assert result["checkpoint"] == "best.pt"
    assert load_model(log / "best.pt").search == search
    assert result["rows"][1]["champion"] == 1
    assert not (log / "1" / "replay").exists()
    for row in result["rows"]:
        stats = row["training"]
        assert stats["decisions"] == stats["replay_decisions"]
        assert 16 <= stats["searched"] < stats["decisions"]
    with csv_path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == "generation champion pre_wins skipped raw_rate wins accepted elapsed".split()
        assert [row["accepted"] for row in reader] == ["True", "False"]
    assert v6.pipeline(cfg, "test", tmp_path) == result
    assert calls == [1, 2, 2]
    with pytest.raises(ValueError, match="Settings"):
        v6.pipeline(replace(cfg, replay=2), "test", tmp_path)
