import csv
import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from catan.bots import HeuristicBot
from catan.engine import ACTION_SPACE_SIZE, Game
from catan.rl.agent import NeuralBot
from catan.rl.config import Config
from catan.rl.encode import INPUT_SIZE, TO_ENGINE, decision
from catan.rl.imitation import _epoch, generate, pipeline, train_bc
from catan.rl.model import PolicyValue
from catan.rl.ppo import masked_kl
from catan.rl.train import train

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
SMOKE = Config.read(CONFIGS / "smoke_v2.yaml")


@pytest.fixture
def root() -> Iterator[Path]:
    with TemporaryDirectory(prefix="catan-v2-") as folder:
        yield Path(folder)


def test_records_replay_and_resume(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("catan.rl.imitation.worker_pool", ThreadPoolExecutor)
    generate(4, 2, root, seed=8, jitter_prob=1., validation_fraction=0.5)
    seen = set()
    for path in root.glob("*.npz"):
        jitter = path.name.startswith("train")
        with np.load(path) as shard:
            obs, mask, action = shard["obs"], shard["mask"], shard["action"]
            outcomes, seats, offsets = shard["outcome"], shard["seat"], shard["offsets"]
            n = len(action)
            assert obs.shape == (n, INPUT_SIZE) and obs.dtype == np.float32
            assert mask.shape == (n, ACTION_SPACE_SIZE) and mask.dtype == np.bool_
            assert action.shape == outcomes.shape == (n,)
            assert mask[np.arange(n), action].all()
            assert (shard["jittered"] == jitter).all()
            assert offsets[0] == 0 and offsets[-1] == n
            for i, seed in enumerate(shard["seeds"]):
                assert seed not in seen
                seen.add(seed)
                game = Game.new(4, seed=int(seed))
                start, end = offsets[i:i + 2]
                for j in range(start, end):
                    seat = game.current_player
                    x, legal = decision(game)
                    assert seats[j] == seat
                    assert np.array_equal(obs[j], x) and np.array_equal(mask[j], legal)
                    move = int(TO_ENGINE[seat, action[j]])
                    if not jitter:
                        assert move == HeuristicBot().act(game, game.legal_actions())
                    game.step(move)
                assert game.is_over
                assert np.array_equal(outcomes[start:end], seats[start:end] == game.winner)
    assert seen == {8, 9, 10, 11}
    before = {p: p.stat().st_mtime_ns for p in root.glob("*.npz")}
    generate(4, 1, root, seed=8, jitter_prob=1., validation_fraction=0.5)
    assert before == {p: p.stat().st_mtime_ns for p in root.glob("*.npz")}


def test_bc_learns_and_early_stops(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("catan.rl.imitation.worker_pool", ThreadPoolExecutor)
    generate(4, 1, root, seed=9)
    torch.manual_seed(9)
    torch.set_num_threads(1)
    model = PolicyValue(SMOKE.hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    files = list(root.glob("train*.npz"))
    first = _epoch(model, files, SMOKE, 0)
    for i in range(4):
        _epoch(model, files, SMOKE, i, optimizer)
    last = _epoch(model, files, SMOKE, 0)
    assert last["ce"] < first["ce"] and last["loss"] < first["loss"]

    # A flat validation sequence must stop at patience and publish epoch one.
    epochs = Mock(return_value=last)
    monkeypatch.setattr("catan.rl.imitation._epoch", epochs)
    bc = train_bc(SMOKE, "flat", root, root)
    assert epochs.call_count == 2 * (1 + SMOKE.imitation.patience)
    assert torch.load(bc, weights_only=True)["epoch"] == 1
    assert torch.load(bc.with_name("latest.pt"), weights_only=True)["stage"] == "bc"


def test_masked_kl_and_schedule() -> None:
    mask = torch.tensor([[True, True, False], [False, True, False]])
    ref = torch.tensor([[0., 0., -torch.inf], [-torch.inf, 1., -torch.inf]], requires_grad=True)
    logits = torch.tensor([[2., -1., 99.], [-torch.inf, 2., -torch.inf]], requires_grad=True)
    assert masked_kl(ref, ref, mask).item() == 0.
    kl = masked_kl(logits, ref, mask)
    assert kl.item() > 0
    kl.backward()
    assert torch.isfinite(logits.grad).all() and (logits.grad[~mask] == 0).all()
    assert ref.grad is None
    assert [SMOKE.kl_weight(i) for i in (1, 2, 3, 4)] == [0.1, 0.05, 0., 0.]
    assert SMOKE.learning_rate(1) < SMOKE.learning_rate(2) == SMOKE.lr
    v1 = Config.read(CONFIGS / "full.yaml")
    assert v1.kl_weight(1) == 0 and v1.learning_rate(1) == v1.lr
    full = Config.read(CONFIGS / "v2.yaml")
    assert full.games_per_worker * full.workers > v1.games_per_worker * v1.workers
    assert (full.eval_every, full.eval_games) == (100, 400)


def test_warm_start_and_pinned_snapshot(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from catan.rl.ppo import update

    monkeypatch.setattr("catan.rl.train.worker_pool", ThreadPoolExecutor)
    monkeypatch.setattr("catan.rl.train.evaluate", Mock(side_effect=[
        {"heuristic_rate": h, "random_rate": 0.} for h in (0.5, 0., 0.25, 0.)
    ]))
    cfg = replace(SMOKE, workers=1, games_per_worker=1, max_turns=4,
                  eval_every=1, updates=1, init_checkpoint="seed.pt")
    initial = PolicyValue(cfg.hidden).state_dict()
    torch.save(dict(model=initial, hidden=cfg.hidden, update=0), root / "seed.pt")

    def inspect(model, optimizer, config, batch, teacher, step):
        if step == 1:
            for k, value in model.state_dict().items():
                assert torch.equal(value, initial[k])
            assert not optimizer.state
        if config.kl_weight(step):
            assert not any(p.requires_grad for p in teacher.parameters())
            for k, value in teacher.state_dict().items():
                assert torch.equal(value, initial[k])
        return update(model, optimizer, config, batch, teacher, step)

    monkeypatch.setattr("catan.rl.ppo.update", inspect)
    latest = train(cfg, "keep", root=root)
    pinned = latest.with_name("policy-00000001.pt")
    original = pinned.read_bytes()
    train(replace(cfg, updates=4), "keep", resume=True, root=root)
    assert pinned.read_bytes() == original
    assert torch.load(latest, weights_only=True)["league"] == [pinned.name, "policy-00000004.pt"]
    assert len(list(latest.parent.glob("policy-*.pt"))) == 2
    assert json.loads(latest.with_name("best.json").read_text())["best_update"] == 1
    assert torch.load(latest.with_name("best.pt"), weights_only=True)["update"] == 1


def test_interrupted_best_save_recovers_without_replay(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from catan.rl.train import save

    monkeypatch.setattr("catan.rl.train.worker_pool", ThreadPoolExecutor)
    evaluate = Mock(side_effect=[{"heuristic_rate": rate, "random_rate": 0.}
                                 for rate in (0., 0.5, 0.)])
    monkeypatch.setattr("catan.rl.train.evaluate", evaluate)
    cfg = replace(SMOKE, workers=1, games_per_worker=1, max_turns=2, updates=2,
                  pool_size=1, eval_every=1, init_checkpoint="seed.pt")
    torch.save(dict(model=PolicyValue(cfg.hidden).state_dict(), hidden=cfg.hidden), root / "seed.pt")

    def interrupt(data: dict, path: Path) -> None:
        if path.name == "latest.pt" and data["update"] == 2:
            raise InterruptedError
        save(data, path)

    with monkeypatch.context() as patch:
        patch.setattr("catan.rl.train.save", interrupt)
        with pytest.raises(InterruptedError):
            train(cfg, "interrupted", root=root)
    directory = root / "checkpoints/interrupted"
    assert torch.load(directory / "latest.pt", weights_only=True)["update"] == 1
    pinned = directory / "policy-00000002.pt"
    original = pinned.read_bytes()
    latest = train(cfg, "interrupted", resume=True, root=root)
    recovered = torch.load(latest, weights_only=True)
    assert recovered["update"] == recovered["best_update"] == 2
    assert recovered["league"] == [pinned.name]
    assert evaluate.call_count == 2
    train(replace(cfg, updates=3), "interrupted", resume=True, root=root)
    assert evaluate.call_count == 3
    assert list(directory.glob("policy-*.pt")) == [pinned]
    assert pinned.read_bytes() == original
    with (root / "runs/interrupted/metrics.csv").open(newline="") as f:
        assert [row["update"] for row in csv.DictReader(f)] == ["1", "2", "3"]


def test_smoke_pipeline_and_restart(root: Path) -> None:
    latest = pipeline(SMOKE, "check", root)
    directory = latest.parent
    report = root / "runs/check/bc-eval.json"
    metrics = report.with_name("metrics.csv")
    results = json.loads(report.read_text())
    assert results["heuristic_games"] == results["random_games"] == SMOKE.eval_games
    for checkpoint in ("bc.pt", "best.pt", "latest.pt"):
        bot = NeuralBot(directory / checkpoint)
        game = Game.new(seed=17)
        moves = game.legal_actions()
        assert bot.act(game, moves) in moves
    with metrics.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == SMOKE.updates
    assert all(np.isfinite(float(row["loss"])) and float(row["bc_kl"]) >= 0 for row in rows)
    assert float(rows[0]["bc_kl"]) > 0 and float(rows[-1]["bc_kl_coef"]) == 0
    assert int(rows[-1]["heuristic_games"]) == SMOKE.eval_games
    files = (latest, directory / "bc.pt", directory / "best.pt", report)
    stamps = [p.stat().st_mtime_ns for p in files]
    pipeline(SMOKE, "check", root)
    assert stamps == [p.stat().st_mtime_ns for p in files]
    with metrics.open(newline="") as f:
        assert list(csv.DictReader(f)) == rows


def test_resume_interrupted_bc_epoch(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("catan.rl.imitation.worker_pool", ThreadPoolExecutor)
    generate(4, 1, root, seed=12)
    cfg = replace(SMOKE, imitation=replace(SMOKE.imitation, epochs=2))
    expected = train_bc(cfg, "continuous", root, root)
    validated = False
    # Interrupt just before the second validation, after changing the model.
    def stop_second_validation(*args):
        nonlocal validated
        if args[3] == cfg.seed:
            if validated:
                raise InterruptedError
            validated = True
        return _epoch(*args)

    with monkeypatch.context() as patch:
        patch.setattr("catan.rl.imitation._epoch", stop_second_validation)
        with pytest.raises(InterruptedError):
            train_bc(cfg, "resumed", root, root)
    actual = train_bc(cfg, "resumed", root, root)
    a, b = [torch.load(path, weights_only=True) for path in (expected, actual)]
    assert a["validation"] == b["validation"]
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k])


def test_legacy_ppo_config_resume(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("catan.rl.train.worker_pool", ThreadPoolExecutor)
    cfg = replace(Config.read(CONFIGS / "full.yaml"), workers=1, games_per_worker=1,
                  max_turns=2, hidden=16, updates=1)
    path = train(cfg, "legacy", root=root)
    old = torch.load(path, weights_only=True)
    for name in ("init_checkpoint", "warmup_updates", "bc_kl_coef", "bc_kl_anneal_updates", "imitation"):
        del old["config"][name]
    for name in ("lr", "bc_kl", "bc_kl_coef"):
        del old["metrics"][name]
    torch.save(old, path)
    train(replace(cfg, updates=2), "legacy", resume=True, root=root)
    assert torch.load(path, weights_only=True)["update"] == 2
