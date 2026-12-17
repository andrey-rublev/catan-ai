import csv
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from catan.engine import ACTION_SPACE_SIZE, Action, ActionType, Game, encode as action_id
from catan.rl.encode import INPUT_SIZE, TO_ENGINE, decision, encode

torch = pytest.importorskip("torch")
from catan.rl.agent import NeuralBot
from catan.rl.config import Config
from catan.rl.evaluate import wilson
from catan.rl.model import PolicyValue
from catan.rl.ppo import loss, update
from catan.rl.rollout import Step, gae, predict
from catan.rl.train import train


def test_features_and_relative_victims():
    game = Game.new(seed=5)
    game.step(game.legal_actions()[0])
    game.step(game.legal_actions()[0])
    view = game.state.public_view(1)
    obs = encode(view)
    assert [x.shape for x in obs] == [(19, 9), (54, 21), (72, 4), (91,)]
    assert obs.flat().shape == (INPUT_SIZE,)
    assert obs.flat().dtype == np.float32
    assert obs.vertices[:, 3].sum() == obs.edges[:, 3].sum() == 1
    assert obs.tiles[view.robber, 8] == 1
    assert np.array_equal(obs.flat(), decision(game)[0])
    game.state.resources[0][0] = 1
    public = decision(game)[0]
    game.state.resources[0][:] = [0, 0, 0, 1, 0]
    assert np.array_equal(public, decision(game)[0])
    for seat in range(4):
        assert sorted(TO_ENGINE[seat]) == list(range(ACTION_SPACE_SIZE))
        relative = action_id(Action(ActionType.MOVE_ROBBER, 3, 1))
        absolute = action_id(Action(ActionType.MOVE_ROBBER, 3, (seat + 1) % 4))
        assert TO_ENGINE[seat, relative] == absolute


def test_masked_sampling_and_worker_parity():
    rng = Random(1)
    game = Game.new(seed=19)
    rows = []
    for _ in range(120):
        x, mask = decision(game)
        assert set(TO_ENGINE[game.current_player, mask]) == set(game.legal_actions())
        rows.append((x, mask))
        game.step(rng.choice(game.legal_actions()))
    x, mask = map(np.stack, zip(*rows))
    torch.manual_seed(1)
    model = PolicyValue(32)
    torch.nn.init.normal_(model.site.weight)
    logits, values = model(torch.from_numpy(x), torch.from_numpy(mask))
    cpu_logits, cpu_values = predict(model.cpu_weights(), x, mask)
    np.testing.assert_allclose(cpu_logits, logits.detach().numpy(), atol=1e-5)
    np.testing.assert_allclose(cpu_values, values.detach().numpy(), atol=1e-6)
    dist = torch.distributions.Categorical(logits=logits)
    assert (dist.probs[~torch.from_numpy(mask)] == 0).all()
    assert mask[np.arange(len(x)), dist.sample((64,)).numpy()].all()


def test_terminal_credit_and_shaping():
    cfg = Config(gae_lambda=1, gamma=1, anneal_updates=2)
    steps = [Step(np.empty(0), np.empty(0), 0, 0, 0.25, vp) for vp in [2, 5]]
    np.testing.assert_allclose(gae(steps, True, 10, cfg, 0), [0.75, 0.75])
    np.testing.assert_allclose(gae(steps, False, 6, cfg, 0.1), [0.15, -0.15])
    assert cfg.bonus(1) > cfg.bonus(2) > cfg.bonus(3) == 0
    assert wilson(0, 4)[1] == pytest.approx(0.48989, abs=1e-4)


def test_one_ppo_step_reduces_loss():
    torch.manual_seed(9)
    model = PolicyValue(32)
    cfg = Config(epochs=1, batch_size=8)
    x = torch.randn(8, INPUT_SIZE)
    mask = torch.zeros((8, ACTION_SPACE_SIZE), dtype=torch.bool)
    mask[:, :3] = True
    actions = torch.arange(8) % 3
    with torch.no_grad():
        logits, _ = model(x, mask)
        old = torch.distributions.Categorical(logits=logits).log_prob(actions)
    advantages = torch.tensor([1., -1.] * 4)
    data = (x, mask, actions, old, advantages, (advantages + 1) / 2)
    before = loss(model, cfg, *data)[0].item()
    update(model, torch.optim.Adam(model.parameters(), lr=cfg.lr), cfg, data)
    assert loss(model, cfg, *data)[0].item() < before


@pytest.fixture
def run_root() -> Iterator[Path]:
    # Windows sandbox accounts can share TEMP but cannot share pytest's per-user directory.
    with TemporaryDirectory(prefix="catan-rl-") as directory:
        yield Path(directory)


def test_smoke_resume_and_bot(run_root: Path):
    cfg = Config.read(Path(__file__).resolve().parents[2] / "configs/smoke.yaml")
    path = train(cfg, "test", root=run_root)
    metrics = run_root / "runs/test/metrics.csv"
    with metrics.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == cfg.updates
    assert rows[-1]["random_games"] == "4"
    assert all(np.isfinite(float(r["loss"])) for r in rows)
    assert len(list(path.parent.glob("policy-*.pt"))) == cfg.pool_size
    game = Game.new(seed=33)
    for greedy in (True, False):
        bot = NeuralBot(path, "cpu", greedy)
        for _ in range(16):
            legal = game.legal_actions()
            choice = bot.act(game, legal)
            assert choice in legal
            game.step(choice)
    with metrics.open("a") as f:
        f.write("4,interrupted")
    train(replace(cfg, updates=cfg.updates + 1), "test", resume=True, root=run_root)
    with metrics.open(newline="") as f:
        assert [int(r["update"]) for r in csv.DictReader(f)] == [1, 2, 3, 4]
    saved = torch.load(path, weights_only=True)
    assert saved["update"] == 4 and saved["optimizer"]["state"]
