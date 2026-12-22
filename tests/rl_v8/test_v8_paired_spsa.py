"""Coverage of the v8 experiment without requiring production weights."""
import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from catan.bots import HeuristicBot
from catan.engine import Game, actions as A
from catan.rl import v8, v8_play, v8_protocol as protocol
from catan.rl.model import PolicyValue
from catan.rl.search import SearchConfig
from catan.rl.trading import room_moves
from catan.rl.v6 import COLUMNS
from catan.rl.v7 import check_ranges
from catan.rl.v8_play import PAIRS, SINGLES
from catan.rl.v8_policy import SCALES, SOURCE, build, parameters
from catan.rl.v8_smoke import deterministic
from catan.rl.v8_spsa import direction, perturb, schedule, update

SEARCH = SearchConfig(samples=5, adaptive=True, draft=True, endgame=True,
                      forecast=True, balanced_opening=True)


def test_v8_score_direction_symmetry_and_bounds() -> None:
    theta = np.array([0., .9, -.9])
    signs = np.array([-1., 1., -1.])
    np.testing.assert_allclose(update(theta, signs, .75, 0, 2.), [-.5, 1., -1.])
    np.testing.assert_array_equal(update(theta, signs, .5, 3, 4.), theta)
    np.testing.assert_array_equal(update(theta, -signs, .25, 10, 2.),
                                  update(theta, signs, .75, 10, 2.))
    assert schedule(10, 2.)[0] < 2 and schedule(10, 2.)[1] < 1
    for i in range(50):
        d = direction(3, i)
        np.testing.assert_array_equal(d, direction(3, i))
        for probe in perturb(theta, d, schedule(i, 2.)[1]):
            assert np.max(np.abs(probe)) <= 2
    for name, scale in SCALES.items():
        assert scale.decode(-2) < parameters({})[name] < scale.decode(2)
        with pytest.raises(ValueError):
            parameters({name: 2.01})
    with pytest.raises(ValueError):
        parameters({"unknown": 1.})
    rows = [dict(theta=[i]) for i in range(4)]
    assert v8.average(rows).item() == 2.5


def test_v8_duration_and_anchor_allowance() -> None:
    cfg = v8.Settings()
    rows = [dict(training=dict(seconds=100.), gate=None, elapsed=100.*i) for i in range(1, 17)]
    assert v8._anchor_boards(cfg, rows) == 160
    rows[0]["gate"] = dict(seconds=640., games=640)
    assert v8._anchor_boards(cfg, rows) == 48
    assert v8._budget(cfg, rows)
    rows[-1]["elapsed"] = 19 * 3600
    assert not v8._budget(cfg, rows)


def test_v8_rotations_and_disjoint_boards(monkeypatch: pytest.MonkeyPatch) -> None:
    assert len(set(PAIRS)) == 6 and len(set(SINGLES)) == 4
    for seat in range(4):
        assert sum(seat in seats for seats in PAIRS) == 3
        assert sum(seat in seats for seats in SINGLES) == 1
    cfg = v8.Settings()
    spans = cfg.ranges() + replace(cfg, smoke=True).ranges()
    assert min(r.start for r in spans) >= 10**12
    check_ranges(spans + [range(1_200_000_000_000, 1_200_000_001_000)])
    assert cfg.seed(v8.TRAIN, 1) >= cfg.seed(v8.TRAIN) + cfg.boards
    monkeypatch.setattr(protocol, "CHECK", v8.TRAIN + 1)
    with pytest.raises(ValueError, match="overlap"):
        v8.Settings()


def test_v8_confirmation_strict_edges() -> None:
    cfg = v8.Settings()
    hard = dict(games=4800, wins=1259, seed=v8.HEAD, opponent="v6a-trader")
    medium = dict(games=2400, wins=1276, seed=v8.MEDIUM, opponent="heuristic")
    times = dict(games=20, seed=v8.TIMER, trade=dict(n=100, p95=49.), build=dict(n=200, p95=49.))
    report = dict(champion=hard, heuristic=medium, control=dict(medium, wins=1300), timing=times)
    assert v8.passed(cfg, report)
    assert not v8.passed(replace(cfg, smoke=True), report)
    for key, change in (("champion", dict(wins=1258)), ("heuristic", dict(wins=1275)),
                        ("control", dict(seed=v8.MEDIUM+1)), ("champion", dict(games=4799)),
                        ("timing", dict(build=dict(n=1, p95=50.))),
                        ("timing", dict(trade=dict(n=1, p95=50.)))):
        assert not v8.passed(cfg, report | {key: report[key] | change})


@pytest.fixture
def source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    source = tmp_path / SOURCE
    source.parent.mkdir(parents=True)
    model = PolicyValue(16, 1)
    torch.save(dict(hidden=16, arch=model.arch, model=model.state_dict(),
                    search=asdict(SEARCH), trade_search="selective"), source)
    for module in (v8, protocol):
        monkeypatch.setattr(module, "DIGEST", v8._digest(source))
    return source


def test_v8_public_information(source: Path, tmp_path: Path) -> None:
    player = v8.export(source, tmp_path / "example.npz")
    bot = build(player, {"margin": -.8, "prior": .3, "floor": -.3})
    heuristic = HeuristicBot()
    observed = set()
    game = Game.new(seed=1_200_000_000_750, player_trades=True)
    while not game.is_over:
        moves = room_moves(game)
        key = "reply" if A.ACCEPT in moves else "offer" if max(moves) >= A.OFFER else None
        if (key and (key not in observed or "swap" not in observed)
                and len(moves) > 1 and A.CANCEL not in moves):
            other = game.clone()
            other.state.dev_deck.reverse()
            other.state.rng.seed(913)
            p = game.current_player
            # Exchange two different hidden cards, preserving hand sizes, bank
            # and any public pledge. No simulated opponent hand is an input.
            hands = other.state.resources
            cards = [(q, r) for q, hand in enumerate(hands) if q not in (p, game.state.turn_player)
                     for r, count in enumerate(hand) if count]
            swap = next(((a, b, r, s) for a, r in cards for b, s in cards
                         if a != b and r != s), None)
            if swap:
                a, b, r, s = swap
                hands[a][r] -= 1
                hands[a][s] += 1
                hands[b][s] -= 1
                hands[b][r] += 1
                observed.add("swap")
            assert other.state.public_view(p) == game.state.public_view(p)
            before = game.state.rng.getstate()
            assert bot.act(game, moves) == bot.act(other, moves)
            assert before == game.state.rng.getstate()
            observed.add(key)
            if len(observed) == 3:
                break
        game.step(heuristic.act(game, moves))
    assert observed == {"offer", "reply", "swap"}


def test_v8_atomic_resume_csv_and_summary(source: Path, tmp_path: Path,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = v8.Settings(workers=1, smoke=True)
    logs = tmp_path / "runs" / "v8-resume"
    calls = []

    def field(pool, player, seed, boards, point, opponent=None, heuristic=False, journal=None):
        calls.append(seed)
        if seed == cfg.seed(v8.MEDIUM) and calls.count(seed) == 1:
            raise InterruptedError
        n = boards * (6 if opponent is not None else 4)
        return dict(seed=seed, seconds=1., games=n, wins=2, draws=0, high=.5,
                    winners=[[0] * (n//boards)] * boards)

    monkeypatch.setattr(v8, "match", field)
    monkeypatch.setattr(v8, "worker_pool", ThreadPoolExecutor)
    monkeypatch.setattr(v8, "timing", lambda *args: dict(seconds=1.))
    with pytest.raises(InterruptedError):
        v8.pipeline(cfg, logs.name, tmp_path)
    frozen = v8._read(logs / "selected.json")
    assert "champion" in v8._read(logs / "progress.json")["confirmation"]
    (logs / "generations.csv").write_text("partial", encoding="utf-8")
    v8.save_json(dict(frozen, sha256="tampered"), logs / "selected.json")
    with pytest.raises(ValueError, match="selection"):
        v8.pipeline(cfg, logs.name, tmp_path)
    v8.save_json(frozen, logs / "selected.json")
    result = v8.pipeline(cfg, logs.name, tmp_path)
    assert v8.pipeline(cfg, logs.name, tmp_path) == result == v8._read(logs / "summary.json")
    assert calls.count(cfg.seed(v8.HEAD)) == 1
    assert result["generations"] == 2 and len(result["screens"]) <= 3
    assert result["sha256"] == frozen["sha256"]
    assert not result["confirmation"]["passed"] and result["checkpoint"] is None
    assert not (logs / "best.pt").exists()
    assert len(v8._read(logs / "parameters.json")["history"]) == 2
    with (logs / "generations.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == COLUMNS
        a, b = reader
        assert a["wins"] == "" and b["wins"] == "2"
    assert deterministic(result) == deterministic(v8.pipeline(cfg, "v8-reference", tmp_path))
    with pytest.raises(ValueError, match="Settings"):
        v8.pipeline(replace(cfg, workers=2), logs.name, tmp_path)


def test_v8_confirmation_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    journal = tmp_path / "head.json"
    seen = []

    def board(player, seed, *args):
        seen.append(seed)
        if seed == v8.HEAD + 64 and len(seen) == 65:
            raise InterruptedError
        return [0, 1, 1, 1]

    monkeypatch.setattr(v8_play, "board", board)
    with ThreadPoolExecutor(1) as pool:
        with pytest.raises(InterruptedError):
            v8.match(pool, v8.Player(), v8.HEAD, 65, {}, journal=journal)
        assert len(v8._read(journal)["winners"]) == 64
        result = v8.match(pool, v8.Player(), v8.HEAD, 65, {}, journal=journal)
        assert seen == [*range(v8.HEAD, v8.HEAD + 65), v8.HEAD + 64]
        assert result["wins"] == 130 and result["games"] == 260
        with pytest.raises(ValueError, match="field"):
            v8.match(pool, v8.Player(), v8.HEAD, 65, {"margin": .1}, journal=journal)


def test_v8_no_mislabelled_checkpoint(source: Path, tmp_path: Path) -> None:
    player = v8.export(source, tmp_path / "champion.npz")
    assert v8._checkpoint(tmp_path, source, player, v8.freeze({"risk": 1.}, "test")) is None
    assert not (tmp_path / "best.pt").exists()
    assert v8._checkpoint(tmp_path, source, player, v8.freeze({"prior": 1.}, "test")) == "best.pt"
    from catan.rl.model import load_model
    model = load_model(tmp_path / "best.pt")
    assert model.trade_search == "selective" and model.search.prior == .115
