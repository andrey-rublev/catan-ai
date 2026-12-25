"""The arms of tools/value_size.py must differ only in what they claim to change."""
from pathlib import Path
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import hard_values as hard
import value_size as size
from catan.rl.encode import INPUT_SIZE


def test_new_blocks_change_nothing_at_first(monkeypatch):
    base = size.ROOT / "checkpoints" / size.BASE / "best.pt"
    if not base.exists():
        pytest.skip("The Hard AI is not installed")
    monkeypatch.setattr(hard, "old_lesson", lambda: size.load_model(base).cpu_weights())
    obs = torch.rand(6, INPUT_SIZE)
    plain, deep = size.start(), size.start(blocks=4)
    assert len(deep.blocks) == len(plain.blocks) + 4
    np.testing.assert_allclose(size.values(deep, obs, "cpu"), size.values(plain, obs, "cpu"), atol=1e-6)
    assert size.start(hidden=1024).hidden == 1024


def test_loads_the_same_games_as_the_run(tmp_path):
    rng = np.random.default_rng(1)
    for seed, n in ((12, 3), (13, 0), (14, 5)):  # A game can have no positions.
        np.savez_compressed(tmp_path / f"{seed}.npz", obs=rng.random((n, INPUT_SIZE)).astype(np.float16),
                            won=rng.random(n) < .5, value=rng.random(n).astype(np.float32))
    ours, theirs = size.load(tmp_path, lambda s: True), hard.load(tmp_path)
    assert ours.keys() == theirs.keys()
    for key in ours:
        np.testing.assert_array_equal(ours[key], theirs[key])
        assert ours[key].dtype == theirs[key].dtype
