from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from random import Random

import numpy as np
import pytest

from catan.bots import STYLES
from catan.engine import Game, Phase, actions as A
from catan.engine.state import Exchange
from catan.rl.encode import (INPUT_SIZE, TRADE_INPUT_SIZE, TRADE_TO_ENGINE,
                             decision, encode, trade_features)
from catan.rl.league import Player, export, match
from catan.rl.rollout import predict
from catan.rl.serving import SEARCH2, load_bot
from catan.rl.v5 import Mix, Settings, passed, pipeline

torch = pytest.importorskip("torch")
from catan.rl.model import PolicyValue, load_model, warm_start_v5


def negotiation() -> Game:
    g = Game.new(seed=5, player_trades=True)
    while g.state.phase != Phase.MAIN:
        g.step(g.legal_actions()[0])
    s = g.state
    s.turn_player = s.current_player = 3
    s.turn = 16
    s.resources = [[0, 2, 0, 0, 0], [0, 1, 0, 0, 0], [0] * 5, [2, 0, 0, 0, 0]]
    s.bank = [17, 16, 19, 19, 19]
    g = Game(s)
    g.step(A.OFFER)
    return g


def test_public_trade_features_and_relative_confirmations() -> None:
    g = negotiation()
    g.step(A.ACCEPT)
    v = g.state.public_view(1)
    x, mask = decision(g, trades=True)
    assert x.shape == (TRADE_INPUT_SIZE,) and mask.shape == (418,)
    np.testing.assert_array_equal(x[:INPUT_SIZE], encode(v).flat())
    assert set(np.flatnonzero(mask)) == {A.ACCEPT, A.DECLINE}
    assert trade_features(v)[1] == pytest.approx(2 / 3)
    assert trade_features(v)[22:26].tolist() == [0, 0, 0, 1]
    assert not np.array_equal(trade_features(v), trade_features(replace(v, pending_offer=A.OFFER + 1)))
    g.step(A.ACCEPT)
    g.step(A.DECLINE)
    _, mask = decision(g, trades=True)
    assert set(np.flatnonzero(mask)) == {A.CANCEL, A.CONFIRM + 1, A.CONFIRM + 2}
    assert TRADE_TO_ENGINE[3, A.CONFIRM + 1] == A.CONFIRM
    g.step(A.CONFIRM)
    v = g.state.public_view(3)
    assert v.last_trade == Exchange(16, 3, 0, A.OFFER)
    assert trade_features(v)[46:54].tolist() == [1, 0, 0, 0, 0, 1, 0, 0]
    assert not np.array_equal(trade_features(v), trade_features(replace(v, last_trade=None)))
    assert not decision(g, trades=True)[1][330]
    assert not decision(Game.new(seed=1), trades=True)[1][330:].any()
    for order in TRADE_TO_ENGINE:
        np.testing.assert_array_equal(np.sort(order), np.arange(418))


@pytest.mark.parametrize("blocks", [0, 2])
def test_warm_start_and_worker_parity(blocks: int) -> None:
    old = PolicyValue(32, blocks)
    model = warm_start_v5(old)
    x, mask = decision(negotiation(), trades=True)
    mask[:] = True
    with torch.no_grad():
        before, value = old(torch.from_numpy(x[:INPUT_SIZE]), torch.from_numpy(mask[:330]))
        after, new_value = model(torch.from_numpy(x), torch.from_numpy(mask))
    torch.testing.assert_close(after[:330], before)
    torch.testing.assert_close(value, new_value)
    assert after[330:].abs().max() < .1
    logits, values = predict(model.cpu_weights(), x[None], mask[None])
    np.testing.assert_allclose(logits[0], after.numpy(), atol=1e-5)
    np.testing.assert_allclose(values[0], value.item(), atol=1e-5)


def test_serving_learned_replies_and_restricted_moves(tmp_path: Path) -> None:
    path = tmp_path / "v5.pt"
    model = PolicyValue(16, trades=True)
    with torch.no_grad():
        model.policy.weight.zero_()
        model.policy.bias[A.DECLINE] = 20
        model.policy.bias[A.CONFIRM + 2] = 20
        model.policy.bias[A.OFFER] = 20
    torch.save(dict(model=model.state_dict(), arch=model.arch, hidden=16,
                    search=asdict(SEARCH2["forecast"])), path)
    g = negotiation()
    bot = load_bot(path)
    worker = export(path, path.with_suffix(".npz")).build(player_trades=True)
    assert bot.act(g, g.legal_actions()) == worker.act(g, g.legal_actions()) == A.DECLINE
    g.step(A.ACCEPT)
    g.step(A.ACCEPT)
    g.step(A.DECLINE)
    assert bot.act(g, g.legal_actions()) == worker.act(g, g.legal_actions()) == A.CONFIRM + 1
    g.step(A.CANCEL)
    g.state.offers = ()
    g = Game(g.state)
    assert bot.act(g, g.legal_actions()) == A.OFFER
    assert bot.act(g, [A.END_TURN]) == A.END_TURN


def test_mix_and_seat_rotations(tmp_path: Path) -> None:
    history = [Player(tmp_path / name) for name in ("old", "current")]
    rng = Random(4)
    assert Mix(1, 0, 0).draw(rng, history) == history[-1]
    assert Mix(0, 1, 0).draw(rng, history) == history[0]
    assert {Mix(0, 0, 1).draw(rng, history).style for _ in range(100)} == set(STYLES)
    with pytest.raises(ValueError):
        Mix(.2, .5, .9)
    with pytest.raises(ValueError):
        Settings(gate_games=5)
    players = dict(candidate=Player(), champion=Player())
    with ThreadPoolExecutor(2) as pool:
        report = match(pool, 2, players, ["candidate"] + ["champion"] * 3,
                       8, 101, player_trades=True, profile=True)
    assert report["table"]["candidate"]["wins"] == 2
    assert report["first_entry_counts"]["OFFER"] > 0
    assert not passed(report)
    report["table"]["candidate"].update(wins=4, low=.8)
    assert not passed(report)
    report["table"]["candidate"].update(wins=5, low=0)
    assert passed(report)


def test_resume_after_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from catan.rl import v5
    old = PolicyValue(16, 1)
    for name in ("v3a-plus", "v3a-search2"):
        directory = tmp_path / "checkpoints" / name
        directory.mkdir(parents=True)
        torch.save(dict(model=old.state_dict(), hidden=16, arch=old.arch,
                        search=asdict(SEARCH2["forecast"])), directory / "best.pt")
    cfg = Settings(workers=1, device="cpu", generations=1, games=1, epochs=1,
                   gate_games=4, style_games=4)
    monkeypatch.setattr(v5, "worker_pool", ThreadPoolExecutor)
    real = v5.match

    def interrupt(*args, **kwargs):
        if kwargs["mixed"]:
            raise InterruptedError
        return real(*args, **kwargs)

    monkeypatch.setattr(v5, "match", interrupt)
    with pytest.raises(InterruptedError):
        pipeline(cfg, "test", tmp_path)
    folder = tmp_path / "runs/test/1"
    gate = (folder / "gate.json").stat().st_mtime_ns
    monkeypatch.setattr(v5, "match", real)
    monkeypatch.setattr(v5, "train_generation", lambda *a: pytest.fail("retrained"))
    summary = pipeline(cfg, "test", tmp_path)
    assert summary == pipeline(cfg, "test", tmp_path)
    assert (folder / "gate.json").stat().st_mtime_ns == gate
    assert summary["generations"] == 1 and not summary["published"]
    assert summary["rows"][0]["styles"]["mixed"]
    new = load_model(folder / "candidate.pt")
    assert torch.equal(old.first.weight, new.first.weight[:, :INPUT_SIZE])
    assert torch.equal(old.policy.weight, new.policy.weight[:330])
    assert new.first.weight[:, INPUT_SIZE:].count_nonzero()
    assert not (tmp_path / "checkpoints/test").exists()
    with pytest.raises(ValueError):
        pipeline(replace(cfg, games=2), "test", tmp_path)
