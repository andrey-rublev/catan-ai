"""rl_v12 must change v11a-turns' values and nothing else, and must keep the network that Hard AI uses now."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import hard_values as hard
import more_values as more
import value_size as size
from catan.engine import Game
from catan.rl import portable, release_gate as release
from catan.rl.encode import INPUT_SIZE
from catan.rl.trading import room_moves


@pytest.fixture
def values(tmp_path):
    if not more.CHAMPION.exists():
        pytest.skip("Requires v11a-turns")
    rng = np.random.default_rng(5)
    old = portable.PortableModel(more.CHAMPION).values
    np.savez(tmp_path / "value.npz", **{k: v + rng.normal(0, .01, v.shape).astype(v.dtype) for k, v in old.items()})
    more.trader.cache_clear()
    yield tmp_path / "value.npz"
    more.trader.cache_clear()


def test_the_match_plays_the_bots_that_the_gate_would_release(values, tmp_path):
    source = more.CHAMPION.with_name("best.pt")
    served = portable.PortableBot(release._prepare(source, tmp_path / "best.pt", values=release._values(values)).weights)
    champion = portable.PortableBot(more.CHAMPION)
    # The gate replaces the champion's own second network.
    np.testing.assert_array_equal(served.model.values["value.bias"], more.network(values)["value.bias"])
    game, changed, opening = Game.new(seed=2_549_000_000_000, player_trades=True), 0, 0
    for _ in range(150):
        moves = room_moves(game)
        move = moves[0]
        if len(moves) > 1:
            move, old = more.trader(values).act(game, moves), more.trader(None).act(game, moves)
            assert (served.act(game, moves), champion.act(game, moves)) == (move, old)
            changed += move != old
            opening += move != old and not game.state.turn
        game.step(move)
    assert changed and not opening


def test_seeds_are_fresh():
    import early_values as early
    assert more.MATCH > max(*hard.SEEDS.values(), *early.SEEDS.values(), 2_531_000_000_000) + 1_000_000


@pytest.mark.parametrize("limit, goes_on, rate, code", [
    (0, False, None, hard.UNLUCKY), (0, True, .264, hard.UNLUCKY), (0, True, .265, 0),
    (9, True, .9, hard.UNLUCKY)])  # A smoke test installs nothing.
def test_a_run_stops_or_goes_on_and_repeats_its_answer(tmp_path, monkeypatch, limit, goes_on, rate, code):
    (tmp_path / "check").mkdir()
    for path in ("check/1.npz", "today.npz", "champion.npz"):
        (tmp_path / path).touch()
    fits = []
    monkeypatch.setattr(hard, "OUT", tmp_path)
    monkeypatch.setattr(more, "TODAY", tmp_path / "today.npz")
    monkeypatch.setattr(more, "CHAMPION", tmp_path / "champion.npz")
    monkeypatch.setattr(hard, "gather", lambda *_: None)
    monkeypatch.setattr(more, "fit", lambda *_: fits.append(1) or dict(goes_on=goes_on))
    monkeypatch.setattr(more, "matches", lambda *_: dict(rate=rate))
    args = SimpleNamespace(out=tmp_path / "out", hours=1., limit=limit, boards=1, workers=1)
    assert [more.run(args), more.run(args)] == [code, code] and len(fits) == 1
    assert (tmp_path / "out" / "match.json").exists() == (rate is not None)
    assert not (tmp_path / "fit.json").exists()  # rl_v11's own results stay as they are.


def test_a_student_learns_its_teachers_and_not_the_results():
    torch.manual_seed(3)
    small = lambda: size.PolicyValue(32, 1)
    obs = torch.rand(2048, INPUT_SIZE).half()
    teachers = small(), small()
    goal = np.mean([size.values(t, obs, "cpu") for t in teachers], 0)
    student = small()
    before = np.abs(size.values(student, obs, "cpu") - goal).mean()
    # The results say that every game is won. Learning them would only lead away, and the start would be kept.
    held = dict(obs=obs[:512].numpy(), won=goal[:512])
    saved, history = size.fit(student, obs, torch.ones(2048), torch.arange(2048), held, 80, 1e-3, "cpu", teachers)
    student.load_state_dict({k: torch.from_numpy(v) for k, v in saved.items()})
    assert np.abs(size.values(student, obs, "cpu") - goal).mean() < .8 * before
    assert len(history) == size.PASSES + 1
