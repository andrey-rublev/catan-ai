"""A Hard AI with a separate value network must be the bot that was measured, and nothing may drop the second network."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

from catan.engine import Game
from catan.rl import portable, release_gate as release
from catan.rl.agent import NeuralBot
from catan.rl.league import Player, export
from catan.rl.model import load_model
from catan.rl.search import SearchBot
from catan.rl.trading import room_moves

HARD = Path("checkpoints/v7a-turns/best.pt")
SEED = 2_505_000_000_000


@pytest.fixture(scope="module")
def values() -> dict:
    if not HARD.exists():
        pytest.skip("Requires v7a-turns")
    learned = Path("runs/hard_values/value-final.npz")
    if learned.exists():
        return release._values(learned)
    rng = np.random.default_rng(3)  # Any other network of the same shape shows what is wired where.
    return {k: v + rng.normal(0, .01, v.shape).astype(v.dtype) for k, v in load_model(HARD).cpu_weights().items()}


@pytest.fixture(scope="module")
def served(values: dict, tmp_path_factory: pytest.TempPathFactory) -> Player:
    return release._prepare(HARD, tmp_path_factory.mktemp("served") / "best.pt", values=values)


def reference(values: dict, folder: Path):
    """The bot of the match itself."""
    import value_refit as refit
    np.savez(folder / "value.npz", **values)
    saved, refit.OUT = refit.OUT, folder
    for make in (refit.student, refit.trader):
        make.cache_clear()
    try:
        return refit.trader()
    finally:
        refit.OUT = saved
        for make in (refit.student, refit.trader):
            make.cache_clear()


def compare(values: dict, served: Player, seed: int, limit: int) -> tuple[int, int]:
    """Decisions compared in one game, and how many of them the second network changed."""
    today, measured = NeuralBot(HARD, trades=True), reference(values, served.weights.parent)
    bots = [NeuralBot(served.weights.with_suffix(".pt"), trades=True), portable.PortableBot(served.weights),
            release._CachedTrader(served)]
    game, n, changed = Game.new(seed=seed, player_trades=True), 0, 0
    while not game.is_over and n < limit:
        moves = room_moves(game)
        move = moves[0]
        if len(moves) > 1:
            old = today.act(game, moves)
            # The match never let the new network play the opening.
            move = measured.act(game, moves) if game.state.turn else old
            assert [bot.act(game, moves) for bot in bots] == [move] * 3
            n, changed = n + 1, changed + (move != old)
        game.step(move)
    return n, changed


def test_plays_like_the_measured_bot(values: dict, served: Player) -> None:
    n, changed = compare(values, served, SEED, 120)
    assert n == 120 and changed


def test_a_model_without_values_is_unchanged(tmp_path: Path) -> None:
    if not HARD.exists():
        pytest.skip("Requires v7a-turns")
    portable.export(HARD, tmp_path / "hard.npz")
    shipped = HARD.with_name("hard.json")
    if shipped.exists():
        assert (tmp_path / "hard.json").read_bytes() == shipped.read_bytes()
    model = portable.PortableModel(tmp_path / "hard.npz")
    assert model.values is None and load_model(HARD).values is None
    assert portable.PortableBot(tmp_path / "hard.npz").planner.main_policy is None


def test_nothing_drops_the_values(served: Player, tmp_path: Path) -> None:
    source = served.weights.with_suffix(".pt")
    for model in (load_model(source), portable.PortableModel(served.weights)):
        with pytest.raises(ValueError, match="separate value network"):
            model.cpu_weights()
    with pytest.raises(ValueError):
        export(source, tmp_path / "player.npz")
    with pytest.raises(ValueError):
        served.build(player_trades=True)
    planners = SearchBot(source), NeuralBot(source).planner, portable.PortableBot(served.weights, trades=False).planner
    assert all(p.main_policy is not None and p.opener.main_policy is None for p in planners)


def test_refuses_damaged_networks(values: dict, served: Player, tmp_path: Path) -> None:
    data = torch.load(served.weights.with_suffix(".pt"), weights_only=True)
    broken = {
        "missing": {k: v for k, v in data["values"].items() if k != "value.bias"},
        "extra": data["values"] | {"more": torch.zeros(1)},
        "shape": data["values"] | {"value.bias": torch.zeros(2)},
        "nan": data["values"] | {"value.bias": torch.full((1,), torch.nan)},
    }
    for name, network in broken.items():
        torch.save(data | {"values": network}, tmp_path / f"{name}.pt")
        with pytest.raises(ValueError):
            load_model(tmp_path / f"{name}.pt")
    # An old manifest over new arrays would hide the second network.
    path = tmp_path / "old.npz"
    path.write_bytes(served.weights.read_bytes())
    meta = json.loads(served.weights.with_suffix(".json").read_text())
    path.with_suffix(".json").write_text(json.dumps(meta | {"version": 1}))
    with pytest.raises(ValueError, match="disagree"):
        portable.PortableModel(path)


def test_coach_uses_the_values_after_the_opening(values: dict, served: Player) -> None:
    from catan.rl.encode import encode
    from catan.rl.rollout import predict_values
    from catan.server.coach import network
    from catan.server.policies import Policy

    policy = Policy("neural", None, trades=True)
    policy.bot = portable.PortableBot(served.weights)
    game, bot = Game.new(seed=SEED + 1), SearchBot(HARD).fast
    first = game.state.public_view(0)
    while game.state.turn < 6:
        game.step(bot.act(game, game.legal_actions()))
    views = [first, game.state.public_view(0)]
    x = np.stack([encode(v).flat() for v in views])
    old = predict_values(policy.bot.model.networks()[0], x)
    new = predict_values(values, x)
    np.testing.assert_allclose(network(policy, views)[1], [old[0], new[1]], atol=1e-6)


def test_gate_input(values: dict, tmp_path: Path) -> None:
    np.savez(tmp_path / "values.npz", **values)
    plain = release._inputs(HARD, HARD, None)
    assert release._inputs(HARD, HARD, None, values=tmp_path / "values.npz") == plain | {
        "values": release._digest(tmp_path / "values.npz")}
