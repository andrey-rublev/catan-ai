"""Thinned playouts must stay unbiased and keep every label with its position."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import value_need as need


def test_thinning_is_unbiased_and_keeps_everything_at_the_limit():
    wins, rng = np.tile([0, 6, 24], 20000).astype(np.uint8), np.random.default_rng(0)
    np.testing.assert_array_equal(need.thin(wins, 24, rng), wins / 24)
    one = need.thin(wins, 1, rng)
    assert set(np.unique(one)) == {0, 1}
    np.testing.assert_allclose([one[i::3].mean() for i in range(3)], [0, .25, 1], atol=.02)


def test_a_sample_keeps_rows_together():
    n = 400
    data = dict(obs=np.arange(n)[:, None], value=np.arange(n), game=np.arange(n) // 100, group=np.arange(n) // 5,
                halves=np.repeat([[0.], [1.]], n, 1))
    extra = dict(obs=np.arange(80)[:, None], value=np.arange(80), wins=np.full(80, 24, np.uint8))
    first, more = need.sample(data, extra, 4, 24)
    assert len(first["value"]) == 100 and len(more["value"]) == 20
    np.testing.assert_array_equal(first["obs"][:, 0], first["value"])
    np.testing.assert_allclose(first["halves"].mean(0), .5)
    np.testing.assert_array_equal(more["wins"], 24)
