"""The rl_v11 check must not reward luck or a simple change of scale, and a run must survive restarts."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import hard_values as hard


def sample(n: int = 60_000):
    """Results drawn from ``truth``, and a network that is too hopeful and knows only part of it."""
    rng = np.random.default_rng(0)
    seen, unseen = rng.normal(-1, .6, n), rng.normal(0, .3, n)
    truth = 1 / (1 + np.exp(-seen - unseen))
    old = 1 / (1 + np.exp(-.15 - 1.1 * seen))
    return dict(won=rng.random(n) < truth, value=old, game=np.arange(n) // 40), truth


def test_recalibration_earns_nothing_and_knowledge_does():
    data, truth = sample()
    w = hard.calibration(data["value"], data["won"])
    np.testing.assert_allclose(w, (-.15 / 1.1, 1 / 1.1), atol=.04)
    fair = hard.calibrated(data["value"], w)
    assert hard.lead(data, fair, data["value"])["ci95"][0] > 0  # Today's network would lose to its own correction.
    assert hard.lead(data, truth, fair)["ci95"][0] > 0
    low, high = hard.lead(data, fair, fair)["ci95"]
    assert low == high == 0


def test_noise_added_to_a_network_never_passes():
    data, _ = sample()
    noisy = np.clip(data["value"] + np.random.default_rng(1).normal(0, .03, len(data["value"])), .01, .99)
    assert hard.lead(data, noisy, data["value"])["ci95"][1] < 0


@pytest.mark.parametrize("low, plain, old, answer", [
    (.1, .1, 1., True), (-.1, .1, 1., False), (.1, .1, 2., False),
    (.1, -.1, 1., False)])  # Ahead only of a badly recalibrated network.
def test_the_check_needs_every_comparison(low, plain, old, answer):
    new = dict(primary=dict(gain=2., ci95=[low, 4.]), plain=dict(gain=2., ci95=[plain, 4.]))
    assert hard.learned(dict(new=new, heuristic_taught=dict(primary=dict(gain=old)))) is answer


def test_load_keeps_games_apart_and_skips_empty_ones(tmp_path):
    for seed, n in ((24, 3), (25, 0), (26, 2)):
        np.savez(tmp_path / f"{seed}.npz", obs=np.full((n, 4), seed, np.float16), won=np.ones(n, bool), value=np.zeros(n))
    assert hard.load(tmp_path)["game"].tolist() == [24] * 3 + [26] * 2
    assert hard.load(tmp_path, lambda s: s % hard.CHOOSING)["obs"][:, 0].tolist() == [26, 26]


@pytest.mark.parametrize("goes_on, rate, code, hours", [
    (False, None, hard.UNLUCKY, [hard.FIRST]),
    (True, .25, hard.UNLUCKY, [hard.FIRST, hard.LAST]),
    (True, .27, 0, [hard.FIRST, hard.LAST])])
def test_a_run_stops_or_goes_on_and_repeats_its_answer(tmp_path, monkeypatch, goes_on, rate, code, hours):
    monkeypatch.setattr(hard, "OUT", tmp_path)
    asked, fits = [], []
    monkeypatch.setattr(hard, "gather", lambda folder, first, until, workers: asked.append(until))
    monkeypatch.setattr(hard, "fit", lambda *_: fits.append(1) or dict(goes_on=goes_on))
    monkeypatch.setattr(hard, "matches", lambda *_: dict(rate=rate))
    args = SimpleNamespace(workers=1, epochs=1, lr=1e-4)
    with pytest.raises(SystemExit):
        hard.run(args)  # Never judge without held-out games.
    (tmp_path / "check").mkdir()
    (tmp_path / "check" / "1.npz").touch()
    assert hard.run(args) == code and asked == hours
    done = len(fits)
    assert hard.run(args) == code and len(fits) == done  # A restart keeps every saved step.


def test_a_full_clock_starts_no_games(tmp_path):
    (tmp_path / "clock.json").write_text(json.dumps(dict(hours=2.)))
    hard.gather(tmp_path, 1, 2., 1)
    assert not list(tmp_path.glob("*.npz"))
