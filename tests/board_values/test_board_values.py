"""The board network must see the island's shape, not the numbering of its corners."""
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[2] / "tools")]

import numpy as np

import board_values as board
import value_gaps as gaps
from catan.rl.encode import INPUT_SIZE


def lively(width=8, rounds=2):
    torch.manual_seed(1)
    model = board.BoardNet(width, rounds)
    for p in model.parameters():  # The rounds start without effect, so give them one.
        torch.nn.init.normal_(p, std=.2)
    return model


def test_turning_the_board_changes_nothing():
    x, model = torch.rand(3, INPUT_SIZE), lively()
    want = model(x)
    for columns in torch.from_numpy(gaps.symmetries()):
        assert torch.allclose(model(x[:, columns]), want, atol=1e-3, rtol=1e-3)


def test_every_corner_edge_and_hex_counts():
    x = torch.rand(1, INPUT_SIZE, requires_grad=True)
    lively()(x).sum().backward()
    assert (x.grad != 0).float().mean() > .95


def test_a_stopped_fit_ends_like_an_unbroken_one(tmp_path, monkeypatch):
    monkeypatch.setattr(board, "BATCH", 8), monkeypatch.setattr(board, "SAVE", 3)
    monkeypatch.setitem(board.ARMS, "tiny", dict(width=4, rounds=1))
    rng = np.random.default_rng(0)
    obs, won = torch.from_numpy(rng.random((40, INPUT_SIZE), np.float32)), torch.from_numpy(rng.integers(0, 2, 40).astype(np.float32))
    held = dict(obs=rng.random((10, INPUT_SIZE), np.float32), won=rng.integers(0, 2, 10))
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    whole = board.fit("tiny", obs, won, held, tmp_path / "a")
    real, calls = torch.save, []

    def stop_after_two(*args):
        real(*args), calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
    monkeypatch.setattr(torch, "save", stop_after_two)
    with pytest.raises(KeyboardInterrupt):
        board.fit("tiny", obs, won, held, tmp_path / "b")
    monkeypatch.setattr(torch, "save", real)
    again = board.fit("tiny", obs, won, held, tmp_path / "b")
    for a, b in zip(whole.state_dict().values(), again.state_dict().values()):
        assert torch.allclose(a, b, atol=1e-6)
