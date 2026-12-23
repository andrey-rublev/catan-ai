from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from catan.engine import Game, actions as A
from catan.rl import v9, v9_gate as gate
from catan.rl.model import PolicyValue
from catan.rl.serving import load_bot
from catan.rl.trading import room_moves
from catan.rl.v9_probe import BOOT, HELD, REFIT, TRAINING

TEST = 1_490_000_000_000


class IsolatedSettings(v9.Settings):
    def seed(self, base: int, index: int = 0) -> int:
        return super().seed(base, index) + 100_000_000_000


def test_v9_seeds_and_time() -> None:
    cfg = v9.Settings(generations=10000)
    smoke = v9.Settings(device="cpu", smoke=True, generations=10000)
    ranges = [*cfg.ranges(), *smoke.ranges(), TRAINING, HELD, range(REFIT, REFIT+1),
              range(BOOT, BOOT+1), range(TEST, TEST+100)]
    v9.check_ranges(ranges)
    assert min(r.start for r in ranges) >= 1_400_000_000_000
    rows = [dict(seconds=110, gate=None, elapsed=(i+1)*110) for i in range(7)]
    assert 0 < v9.check_games(cfg, rows, 110) * v9.check_cost(cfg, rows) < 8*110/4
    assert v9.budget(cfg, rows)
    rows[-1]["elapsed"] = 71900
    assert not v9.budget(cfg, rows)
    assert v9.rollback(270, 1200) and not v9.rollback(271, 1200)


def test_v9_exact_gate() -> None:
    report = dict(champion=dict(seed=gate.HARD, games=4800, wins=1259),
                  heuristic=dict(seed=gate.MEDIUM, games=2400, wins=1276),
                  control=dict(seed=gate.MEDIUM, games=2400, wins=1300),
                  timing=dict(seed=gate.CLOCK, games=20, trade=dict(n=1, p95=49.9),
                              build=dict(n=1, p95=49.9)))
    assert gate.passed(report, False)
    assert not gate.passed(report, True)
    for key in ("champion", "heuristic"):
        report[key]["wins"] -= 1
        assert not gate.passed(report, False)
        report[key]["wins"] += 1
    for key in ("trade", "build"):
        report["timing"][key]["p95"] = 50
        assert not gate.passed(report, False)
        report["timing"][key]["p95"] = 49


@pytest.fixture
def source(tmp_path: Path) -> tuple[str, str]:
    torch.manual_seed(TEST)
    model = PolicyValue(512, 4)
    path = tmp_path / "trader.pt"
    torch.save(dict(hidden=512, arch=model.arch, model=model.state_dict(),
                    search=asdict(v9.PLANNER), trade_search="selective"), path)
    return str(path), v9._digest(path)


def test_v9_resume_and_serve(tmp_path: Path, source: tuple[str, str],
                             monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = IsolatedSettings(start=source, champion=source, smoke=True, workers=1, device="cpu",
                           games=1, generations=1, interval=1, gate_games=4, screen_games=4)
    calls = []

    def play(players, seed, hard):
        calls.append(seed)
        if seed == cfg.seed(gate.MEDIUM) and calls.count(seed) == 1:
            raise InterruptedError
        return dict(seed=seed, winners=[[0, 1, 2, 3]] * (1 if hard else 2))

    monkeypatch.setattr(v9, "worker_pool", ThreadPoolExecutor)
    monkeypatch.setattr(gate, "worker_pool", ThreadPoolExecutor)
    monkeypatch.setattr(gate, "timing", lambda *args: dict(seconds=1))
    monkeypatch.setattr(gate, "board", play)
    monkeypatch.setattr("catan.rl.v7_trader_gate.board", play)
    run = "v9-test"
    logs = tmp_path / "runs" / run
    with pytest.raises(InterruptedError):
        v9.pipeline(cfg, run, tmp_path)
    frozen = v9._digest(logs / "selected.pt")
    (logs / "generations.csv").write_text("")
    result = v9.pipeline(cfg, run, tmp_path)
    assert v9.pipeline(cfg, run, tmp_path) == result
    with np.load(logs / "1/replay/000000.npz") as replay:
        value_only = ~replay["searched"]
        assert value_only.sum() >= result["rows"][0]["training"]["negotiations"] > 0
        assert (replay["root"][value_only] == -1).all()
        assert not replay["target"][value_only].any()
        assert set(replay["outcome"][value_only]) == {0., 1.}
    assert calls.count(cfg.seed(gate.HARD)) == 1
    assert result["sha256"] == frozen and not (logs / "best.pt").exists()
    assert len((logs / "generations.csv").read_text().splitlines()) == 2
    bot = load_bot(logs / "selected.pt")
    assert bot.negotiating is not None and bot.model.search == v9.PLANNER
    assert bot.model.hidden == 512 and bot.model.arch == {"blocks": 4}
    game = Game.new(seed=TEST+1, player_trades=True)
    assert bot.act(game, room_moves(game)) in room_moves(game)


def test_v9_public_targets_and_serving_parity(source: tuple[str, str], tmp_path: Path) -> None:
    from catan.bots import HeuristicBot
    from catan.rl.v7_train import mix
    from catan.rl.v9_play import build, decide

    bot = build(v9.export(Path(source[0]), tmp_path / "base.npz"), None)
    medium = HeuristicBot()
    seen = set()
    game = Game.new(seed=TEST+2, player_trades=True)
    while not game.is_over:
        moves = room_moves(game)
        key = ("confirm" if A.CANCEL in moves else "reply" if A.ACCEPT in moves else
               "offer" if max(moves) >= A.OFFER else "ordinary")
        if len(moves) > 1 and (key not in seen or "swap" not in seen and key == "reply"):
            other = game.clone()
            other.state.dev_deck.reverse()
            other.state.rng.seed(TEST+3)
            p = game.current_player
            hands = other.state.resources
            cards = [(q, r) for q, hand in enumerate(hands)
                     if q not in (p, game.state.turn_player) for r, n in enumerate(hand) if n]
            pair = next(((a, b, i, j) for a, i in cards for b, j in cards
                         if a != b and i != j), None)
            if pair and key == "reply":
                a, b, i, j = pair
                hands[a][i] -= 1
                hands[b][j] -= 1
                hands[b][i] += 1
                hands[a][j] += 1
                seen.add("swap")
            assert game.state.public_view(p) == other.state.public_view(p)
            before = game.state.rng.getstate()
            row, root, use = decide(bot, game, moves)
            copy, value, policy = decide(bot, other, room_moves(other))
            assert row.action == copy.action == bot.act(game, moves)
            assert before == game.state.rng.getstate()
            assert (root, use) == (value, policy)
            for x, y in zip(row[1:], copy[1:]):
                np.testing.assert_array_equal(x, y)
            if key in ("reply", "confirm") or row.action >= A.OFFER:
                assert root is None and not use and not row.target.any() and row.mask.any()
            elif use:
                assert row.target.sum() == pytest.approx(1.) and not row.target[~row.mask].any()
            seen.add(key)
        game.step(medium.act(game, moves))
        if len(seen) == 5:
            break
    assert seen == {"ordinary", "offer", "reply", "confirm", "swap"}
    wins = torch.tensor([1., 0., 1.])
    assert mix(wins, torch.tensor([-1., -1., .5]), .5).tolist() == [1., 0., .75]

