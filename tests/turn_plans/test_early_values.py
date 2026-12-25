"""The early look at rl_v11 must change the Hard AI's values and nothing else."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import early_values as early
from catan.rl.portable import PortableModel


@pytest.fixture
def network(tmp_path, monkeypatch):
    path = early.ROOT / "checkpoints" / early.BASE / "hard.npz"
    if not path.exists():
        pytest.skip("The Hard AI is not installed")
    weights = {k: v + 1 for k, v in PortableModel(path).cpu_weights().items()}
    np.savez(tmp_path / "new.npz", **weights)
    monkeypatch.setattr(early, "NETWORK", tmp_path / "new.npz")
    early.trader.cache_clear()
    yield weights
    early.trader.cache_clear()


def test_only_the_values_change(network):
    today, copy, new = (early.trader(arm).planner for arm in early.ARMS)
    assert today.main_policy is None and today.config == copy.config == new.config
    for name, value in today.weights.items():
        np.testing.assert_array_equal(copy.weights[name], value)
        assert not np.shares_memory(copy.weights[name], value)
        np.testing.assert_array_equal(new.main_policy[name], value)
        np.testing.assert_array_equal(new.weights[name], network[name])


def test_seeds_are_fresh():
    from hard_values import SEEDS
    assert min(early.SEEDS.values()) > max(SEEDS.values()) + 600
    assert early.SEEDS["match"] + 1200 <= early.SEEDS["latency"]
