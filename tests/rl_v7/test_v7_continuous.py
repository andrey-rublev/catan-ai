"""Continuous learning, selection boundaries and recovery using tiny synthetic shards."""
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from catan.engine import Game
from catan.rl import v7
from catan.rl.encode import decision
from catan.rl.model import PolicyValue, load_model
from catan.rl.search import SearchBot, SearchConfig
from catan.rl.v7_play import search
from catan.rl.v7_train import learning_rate, mix, update_ema

SERVING = SearchConfig(samples=5, draft=True, adaptive=True, balanced_opening=True,
                       endgame=True, forecast=True)


def test_ema_schedule_and_mix() -> None:
    model = torch.nn.Linear(2, 1)
    ema = {k: torch.zeros_like(v) for k, v in model.named_parameters()}
    update_ema(ema, model, .75)
    for name, param in model.named_parameters():
        torch.testing.assert_close(ema[name], .25 * param)
        assert not ema[name].requires_grad
    y, root = torch.tensor([1., 0., 1.]), torch.tensor([0., .8, -1.])
    torch.testing.assert_close(mix(y, root, .25), torch.tensor([.75, .2, 1.]))
    torch.testing.assert_close(mix(y, root, 0), y)
    torch.testing.assert_close(mix(y, None, 1), y)
    assert learning_rate(1, 150, 300) == 1
    assert learning_rate(1, 1, 300) < learning_rate(1, 300, 300) == pytest.approx(.2)


def test_ranges_and_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    assert v7.rollback(270, 1200)
    assert not v7.rollback(271, 1200)
    assert not v7.rollback(300, 1200)
    cfg = v7.Settings()
    assert [cfg.seed(x) for x in (v7.TRAIN, v7.PERIODIC, v7.SCREEN, v7.CONFIRM)] == [
        700_000_000_000, 720_000_000_000, 740_000_000_000, 760_000_000_000]
    v7.check_ranges([range(4, 8), range(0, 4)])
    with pytest.raises(ValueError):
        replace(cfg, screen_games=7)
    with pytest.raises(ValueError):
        replace(cfg, games=v7.STRIDE+1)
    monkeypatch.setattr(v7, "PERIODIC", v7.TRAIN + 1)
    with pytest.raises(ValueError, match="overlap"):
        v7.Settings()


def test_window_sampling(tmp_path: Path) -> None:
    for n in (1, 2, 5, 6):
        folder = tmp_path / str(n) / "replay"
        folder.mkdir(parents=True)
        for i in range(5):
            (folder / f"{i}.npz").touch()
    paths = v7.replay_sample(tmp_path, [2, 5, 6], 2, 42)
    assert len(set(paths)) == 10
    assert paths == v7.replay_sample(tmp_path, [2, 5, 6], 2, 42)
    assert sum(p.parts[-3] == "6" for p in paths) == 5
    assert all(p.parts[-3] != "1" for p in paths)
    with pytest.raises(FileNotFoundError):
        v7.replay_sample(tmp_path, [3, 5], 2, 42)


def test_root_teacher() -> None:
    bot = SearchBot(PolicyValue(16, 1).cpu_weights(), SERVING)
    game = Game.new(seed=44)
    moves = game.legal_actions()
    for scale in (1, 2):
        row, value = search(bot, game, moves, scale)
        assert 0 <= value <= 1 and row.action in moves
        assert row.target.sum() == pytest.approx(1.)
        assert not row.target[~row.mask].any()
        if scale == 1:
            assert row.action == bot.act(game, moves)


def _fake_shard(pool, folder, player, seed, *args) -> dict:
    folder.mkdir(parents=True)
    obs, mask = decision(Game.new(seed=seed))
    np.savez(folder / "tiny.npz", obs=obs[None], mask=np.packbits(mask[None], axis=1),
             target=np.array([mask / mask.sum()], np.float32), searched=np.array([True]),
             margin=np.array([.2], np.float32), outcome=np.ones(1, np.float32),
             root=np.array([.4], np.float32))
    return dict(decisions=1, searched=1)


def test_resume_rollback_and_frozen_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "checkpoints" / v7.BASE / "best.pt"
    source.parent.mkdir(parents=True)
    model = PolicyValue(16, 1)
    torch.save(dict(model=model.state_dict(), hidden=16, arch=model.arch,
                    search=asdict(SERVING)), source)
    cfg = v7.Settings(device="cpu", workers=1, generations=5, games=1, interval=2,
                      replay=2, passes=2, batch=8)
    logs = tmp_path / "runs" / "tiny"
    monkeypatch.setattr(v7, "worker_pool", ThreadPoolExecutor)
    monkeypatch.setattr(v7, "generate", _fake_shard)
    calls = []

    def match(pool, workers, players, field, games, seed):
        assert players["candidate"].search == SERVING
        assert field == ["candidate"] + [field[1]] * 3
        calls.append(seed)
        if seed == v7.PERIODIC and calls.count(seed) == 1:
            raise InterruptedError
        if seed == v7.CONFIRM + v7.STRIDE and calls.count(seed) == 1:
            raise InterruptedError
        wins = {v7.PERIODIC: 300, v7.PERIODIC + v7.STRIDE: 270,
                v7.SCREEN: 190, v7.SCREEN + v7.STRIDE: 201,
                v7.CONFIRM: 1259, v7.CONFIRM + v7.STRIDE: 1104}[seed]
        if seed >= v7.CONFIRM:
            assert json.loads((logs / "progress.json").read_text())["selected"] == 5
        low, high = v7.wilson(wins, games)
        return dict(table=dict(candidate=dict(wins=wins, rate=wins/games, low=low, high=high)),
                    seconds=.001, draws=0)

    monkeypatch.setattr(v7, "match", match)
    with pytest.raises(InterruptedError):
        v7.pipeline(cfg, "tiny", tmp_path)
    partial = torch.load(logs / "2/candidate.pt", weights_only=True)
    (logs / "generations.csv").write_text("partial")
    with pytest.raises(InterruptedError):
        v7.pipeline(cfg, "tiny", tmp_path)
    resumed = torch.load(logs / "2/candidate.pt", weights_only=True)
    torch.testing.assert_close(resumed, partial, rtol=0, atol=0)
    result = v7.pipeline(cfg, "tiny", tmp_path)
    assert result == json.loads((logs / "summary.json").read_text())
    assert result["rows"][3]["rollback"] and result["rows"][4]["champion"] == 2
    assert result["window"] == [2, 5]
    assert not (logs / "3").exists() and not (logs / "4").exists()
    assert result["confirmation"]["passed"] and not result["published"]
    assert result["confirmation"]["champion"]["games"] == 4800
    assert result["confirmation"]["heuristic"]["games"] == 2400
    assert load_model(logs / "best.pt").search == SERVING
    assert v7.pipeline(cfg, "tiny", tmp_path) == result
    assert calls.count(v7.CONFIRM) == 1
    assert calls.count(v7.SCREEN) == 1
    with (logs / "generations.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == "generation champion pre_wins skipped raw_rate wins accepted elapsed".split()
    assert rows[0]["skipped"] == "True" and rows[0]["wins"] == ""
    assert rows[1]["wins"] == "300" and rows[1]["accepted"] == "True"
    assert rows[3]["accepted"] == "False"
    with pytest.raises(ValueError, match="Settings"):
        v7.pipeline(replace(cfg, lr=.01), "tiny", tmp_path)
