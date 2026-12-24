"""The probe's statistics must not mistake playout noise for network error or for a better turn."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[2] / "tools")]

from value_probe import pick, report_leaves, report_ranking


def test_playout_noise_is_not_network_error():
    rng = np.random.default_rng(3)
    rows = []
    for i in range(6000):
        p = rng.uniform(.05, .6)
        rows.append((i // 10, dict(value=p + rng.normal(.03, .04), hard=[int(rng.binomial(8, p)), 8],
                                   heuristic=[int(rng.binomial(400, p)), 400], turn=30, vp=4, cards=3, rival=4, race=False)))
    result = report_leaves(rows)
    every = result["groups"]["all"]
    assert abs(every["bias"][0] - 3) < 1
    assert abs(every["mse"][0] - .0025) < .002  # The raw squared error is about .025.
    assert abs(result["heuristic_mse"][0]) < .002
    assert result["hard_fit"]["heuristic_minus_network"][0] > .5


def test_choosing_among_equal_turns_shows_no_gain():
    rng = np.random.default_rng(4)

    def noise():
        return [rng.normal(0, .02, 4).tolist(), [.02] * 4]

    rows = [(i // 10, dict(evaluator=noise(), a=noise(), b=noise())) for i in range(4000)]
    result = report_ranking(rows)
    assert result["primary"]["changes"] > .3
    assert abs(result["primary"]["points_per_100_turns"]) < 2 * result["primary"]["ci95"]
    assert not result["room"]


def test_pick_keeps_the_usual_turn_without_a_clear_lead():
    assert pick([.01, -.02], [.02, .02], 1.) is None
    assert pick([.01, .05], [.02, .02], 1.) == 1
    assert pick([0., 0.], [0., 0.], 1.) is None
