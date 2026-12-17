import json
from dataclasses import asdict, replace
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from catan.bots import HeuristicBot
from catan.engine import Game, Phase
from catan.rl.agent import NeuralBot
from catan.rl.config import Config
from catan.rl.encode import decision
from catan.rl.model import PolicyValue, load_model
from catan.rl.rollout import predict
from catan.rl.search import SearchBot, SearchConfig, determinize
from catan.rl.v3 import pipeline

ROOT = Path(__file__).resolve().parents[2]
SMOKE = Config.read(ROOT / "configs/smoke_v3.yaml")


@pytest.mark.parametrize("run", ["full-v1", "v2a"])
def test_legacy_files(run: str, tmp_path: Path) -> None:
    path = ROOT / "checkpoints" / run / "best.pt"
    if not path.exists():  # Weights are gitignored on clean checkouts.
        path = tmp_path / "old.pt"
        torch.save(dict(hidden=32, model=PolicyValue(32).state_dict()), path)
    bot = NeuralBot(path)
    assert bot.planner is None
    game = Game.new(seed=9)
    legal = game.legal_actions()
    assert bot.act(game, legal) in legal


def test_residual_mirror_and_checkpoint_search(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    model = PolicyValue(64, 4)
    path = tmp_path / "new.pt"
    cfg = SearchConfig(samples=2, seed=903)
    torch.save(dict(model=model.state_dict(), hidden=64, arch=model.arch,
                    search=asdict(cfg)), path)
    loaded = load_model(path)
    assert loaded.arch == {"blocks": 4} and loaded.search == cfg
    game = Game.new(seed=34)
    bot = NeuralBot(path)
    assert bot.planner and bot.planner.config == cfg
    inputs = []
    for _ in range(50):
        inputs.append(decision(game))
        game.step(HeuristicBot().act(game, game.legal_actions()))
    x, masks = map(np.stack, zip(*inputs))
    # Exercise the entire site and city heads, not only the legal prefix.
    masks[0] = True
    with torch.no_grad():
        expected = loaded(torch.from_numpy(x), torch.from_numpy(masks))
    for y, ref in zip(predict(loaded.cpu_weights(), x, masks), expected):
        np.testing.assert_allclose(y, ref.numpy(), atol=1e-5)
    game = Game.new(seed=8)
    for _ in range(18):
        moves = game.legal_actions()
        assert bot.act(game, moves) == bot.planner.act(game, moves)
        game.step(moves[0])


def test_reconstruction_and_continuation() -> None:
    bot = HeuristicBot()
    phases = set()
    for seed in range(12):
        game = Game.new(seed=seed)
        while not game.is_over:
            view = game.state.public_view(game.current_player)
            phases.add(view.phase)
            world = determinize(view, Random(seed + view.turn))
            s = world.state
            assert s.public_view(view.player) == view
            assert world.legal_actions() == game.legal_actions()
            assert all(sum(row[r] for row in s.resources) + s.bank[r] == 19 for r in range(5))
            remaining = [sum(row[r] for row in s.dev_cards) + s.dev_deck.count(r)
                         for r in range(5)]
            assert remaining[0] + sum(s.knights) == 14 and remaining[4] == 5
            assert all(0 <= n <= 2 for n in remaining[1:4])
            if s.phase == Phase.FREE_ROAD:
                assert remaining[1] < 2
            for _ in range(5):
                if world.is_over:
                    break
                world.step(bot.act(world, world.legal_actions()))
            game.step(bot.act(game, game.legal_actions()))
    assert phases == set(Phase) - {Phase.OVER}


def test_indistinguishable_worlds_and_budget() -> None:
    game = Game.new(seed=23)
    fast = HeuristicBot()
    while not game.is_over:
        view = game.state.public_view(game.current_player)
        moves = game.legal_actions()
        if (view.phase == Phase.MAIN and len(moves) >= 3 and
                sum(view.dev_counts) > view.dev_counts[view.player] and
                sum(n > 0 for n in view.resource_counts) >= 3):
            break
        game.step(fast.act(game, moves))
    assert not game.is_over
    original_rng = game.state.rng.getstate()
    other = determinize(view, Random(54))
    assert other.state.rng.getstate() != original_rng
    twin = other.state.public_view(view.player)
    assert twin == view
    samples = set()
    for seed in range(20):
        a = determinize(view, Random(seed))
        b = determinize(twin, Random(seed))
        assert a.state.resources == b.state.resources
        assert a.state.dev_cards == b.state.dev_cards
        assert a.state.dev_deck == b.state.dev_deck
        assert a.state.rng.getstate() == b.state.rng.getstate()
        samples.add(tuple(a.state.dev_deck))
    assert len(samples) > 1
    planner = SearchBot(PolicyValue(48, 2).cpu_weights(), SearchConfig(seed=432))
    for position in [game, other, Game.new(seed=22)]:
        legal = position.legal_actions()
        start = perf_counter()
        result = planner.act(position, legal)
        assert perf_counter() - start < 1.5
        assert result in legal and planner.act(position, legal) == result
    assert planner.act(game, moves) == planner.act(other, moves)
    assert game.state.rng.getstate() == original_rng
    assert game.state.public_view(game.current_player) == view


def test_v3_pipeline_resume_and_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import catan.rl.v3 as driver

    teacher = tmp_path / "teacher.pt"
    torch.save(dict(hidden=24, model=PolicyValue(24).state_dict()), teacher)
    cfg = replace(SMOKE, imitation=replace(SMOKE.imitation, teacher=teacher.name))
    logs = tmp_path / "runs/trial"
    directory = logs / "checkpoints"
    measure = driver._measure

    def interrupt(*args, **kwargs):
        result = measure(*args, **kwargs)
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(driver, "_measure", interrupt)
        with pytest.raises(InterruptedError):
            pipeline(cfg, "trial", tmp_path)
    assert not (directory / "best.pt").exists() and not (directory / "best.json").exists()
    cached = next(logs.glob("select-*.json"))
    stamp = cached.stat().st_mtime_ns
    target = pipeline(cfg, "trial", tmp_path)
    assert cached.stat().st_mtime_ns == stamp
    summary = json.loads((logs / "summary.json").read_text())
    assert summary == json.loads(target.with_suffix(".json").read_text())
    assert len(summary["selection"]) == 10
    assert all(s["seed"] == cfg.final_seed for s in summary["selection"].values())
    assert summary["bc"]["random_games"] == cfg.final_games
    assert summary["trained"]["search"] is None
    assert summary["best_search"]["search"] is not None
    assert summary["best_search"]["sha256"] == summary["search_control"]["sha256"]
    for key in ("bc", "trained", "trained_search", "best_search", "deployed"):
        assert summary[key]["heuristic_games"] == cfg.final_games
        assert summary[key]["seed"] == cfg.final_seed + cfg.final_games
    assert bool(NeuralBot(target).planner) == bool(summary["deployed"]["search"])
    assert load_model(directory / "bc.pt").arch == {"blocks": cfg.blocks}
    assert len(list(directory.glob("candidate-*.pt"))) == 3
    finished = target.stat().st_mtime_ns
    pipeline(cfg, "trial", tmp_path)
    assert target.stat().st_mtime_ns == finished
    with pytest.raises(ValueError, match="overlap"):
        replace(cfg, final_seed=1_000_000_000)
    full = Config.read(ROOT / "configs/v3.yaml")
    assert full.final_games == 2000 and full.publish and full.workers == 28
