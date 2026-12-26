from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator

import pytest
import torch

from catan.engine import Game, actions as A
from catan.rl import portable, release_gate, v8, v8_play, v9, v10
from catan.rl.agent import NeuralBot
from catan.rl.search import OpeningSearch, TurnSearch
from catan.rl.trading import room_moves
from catan.rl.v7 import _digest, _read, check_ranges
from catan.rl.v8_policy import PLAN, TRADE, parameters
from catan.rl.v10_policy import Champion, active, build

SOURCE = Path("checkpoints/v7a-trader/best.pt").resolve()
DIGEST = "fced05d89fad4fc2b9dc09f720d78c9c475239ca86ca20e55da7acb0938b0081"
needs_source = pytest.mark.skipif(not SOURCE.is_file(), reason="Install v7a-trader")


@pytest.fixture
def tmp_path() -> Iterator[Path]:
    with TemporaryDirectory() as folder:
        yield Path(folder)


def test_ranges() -> None:
    reserved = [range(0, 10**12), range(1_200_000_000_000, 1_410_000_000_000),
                range(1_600_000_000_000, release_gate.SMOKE + 1_000_000)]
    for smoke in (False, True):
        reserved += v8.Settings(smoke=smoke).ranges()
        reserved += v9.Settings(device="cpu", smoke=smoke).ranges()
        reserved += v10.Settings(smoke=smoke).ranges()
    check_ranges(reserved)


@needs_source
def test_reject_inputs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="SHA-256"):
        v10.pipeline(v10.Settings(), "wrong", SOURCE, "0" * 64, tmp_path)
    data = torch.load(SOURCE, map_location="cpu", weights_only=True)
    data.pop("trade_search")
    path = tmp_path / "unsupported.pt"
    torch.save(data, path)
    with pytest.raises(ValueError, match="selective or tuned"):
        v10.pipeline(v10.Settings(), "unsupported", path, _digest(path), tmp_path)


def check_center(path: Path, folder: Path, expected: dict) -> None:
    champion = Champion.export(path, folder / "center.npz")
    assert champion.decode(dict.fromkeys(active(champion.search), 0.)) == expected
    released = NeuralBot(path, trades=True)
    center, control = build(champion, {}), build(champion, None)
    game = Game.new(seed=2_200_000_000_000, player_trades=True)
    for _ in range(120):
        moves = room_moves(game)
        action = released.act(game, moves)
        assert center.act(game, moves) == control.act(game, moves) == action
        if len(moves) > 1 and max(moves) >= A.OFFER:
            return
        game.step(action)
    pytest.fail("No trade decision reached")


@needs_source
@pytest.mark.parametrize("opening", [None, "docs/openings.json"])
def test_turn_plan_champion(tmp_path: Path, opening: str | None) -> None:
    """Tuning a champion with turn plans keeps them, in play and in the promoted checkpoint."""
    torch.set_num_threads(1)
    turns = _read(Path("docs/turn_plans.json"))
    source = tmp_path / "turns" / "best.pt"
    source.parent.mkdir()
    careful = _read(Path(opening)) if opening else {}
    release_gate._prepare(SOURCE, source, turns=turns, opening=careful)
    check_center(source, tmp_path, parameters({}) | {"plan_lead": turns["plan_lead"]})

    champion = Champion.export(source, tmp_path / "champion.npz")
    assert "prior" not in active(champion.search) and len(active(champion.search)) == len(v8.ACTIVE)
    point = {"plan_lead": -1., "margin": 1.}
    values = champion.decode(point)
    selected = dict(source_sha256=_digest(source), parameters=values)
    v10._checkpoint(tmp_path, source, champion, selected)
    released = NeuralBot(tmp_path / "best.pt", trades=True).model.search
    for search in (build(champion, point).planner.config, released):
        assert isinstance(search, TurnSearch)
        assert {k: getattr(search, k) for k in turns} == turns | {"plan_lead": .005}
        assert search.prior == champion.search.prior
        assert type(search) is type(champion.search) is (OpeningSearch if opening else TurnSearch)
        assert all(getattr(search, k) == x for k, x in careful.items())


@needs_source
def test_turn_plan_run(tmp_path: Path, monkeypatch) -> None:
    """A whole run tunes plan_lead, resumes to the same result and leaves v8 as it was."""
    torch.set_num_threads(1)
    source = tmp_path / "turns" / "best.pt"
    source.parent.mkdir()
    release_gate._prepare(SOURCE, source, turns=_read(Path("docs/turn_plans.json")))
    before = v8.ACTIVE

    def field(pool, player, seed, boards, point, opponent, heuristic, **kwargs):
        games = boards * (6 if opponent else 4)
        return dict(seed=seed, games=games, wins=min(games, 1259), draws=0, seconds=1., winners=[],
                    opponent="heuristic" if heuristic else "minus")

    monkeypatch.setattr(v8_play, "match", field)
    monkeypatch.setattr(v10, "timing", lambda player, point, seed, games: dict(
        seed=seed, games=games, seconds=1., trade=dict(n=1, p95=1.), build=dict(n=1, p95=1.)))
    monkeypatch.setattr(v8, "worker_pool", ThreadPoolExecutor)
    monkeypatch.setattr(v8, "_budget", lambda cfg, rows: not rows)
    args = v10.Settings(), "test", source, _digest(source), tmp_path
    result = v10.pipeline(*args)
    selected = _read(tmp_path / "runs/test/selected.json")
    assert "plan_lead" in selected["point"] and "prior" not in selected["point"]
    assert NeuralBot(tmp_path / "runs/test/best.pt", trades=True).model.search.plan_lead == \
        selected["parameters"]["plan_lead"] != .01
    assert v10.pipeline(*args) == result
    assert v8.ACTIVE == before


@needs_source
def test_synthetic_promotion_and_centers(tmp_path: Path, monkeypatch) -> None:
    torch.set_num_threads(1)
    check_center(SOURCE, tmp_path, parameters({}))

    def field(pool, player, seed, boards, point, opponent, heuristic, **kwargs):
        games = boards * (6 if opponent else 4)
        wins = (1300 if point is None else 1276) if heuristic else min(games, 1259)
        return dict(seed=seed, games=games, wins=wins, draws=0, seconds=1., winners=[],
                    opponent="heuristic" if heuristic else "minus")

    def audit(player, point, seed, games):
        return dict(seed=seed, games=games, seconds=1., trade=dict(n=1, p95=49.9),
                    build=dict(n=1, p95=49.9))

    monkeypatch.setattr(v8_play, "match", field)
    monkeypatch.setattr(v10, "timing", audit)
    monkeypatch.setattr(v8, "worker_pool", ThreadPoolExecutor)
    monkeypatch.setattr(v8, "_budget", lambda cfg, rows: not rows)
    cfg = v10.Settings()
    result = v10.pipeline(cfg, "test", SOURCE, DIGEST, tmp_path)
    logs = tmp_path / "runs/test"
    selected = _read(logs / "selected.json")
    assert selected["source_sha256"] == DIGEST
    assert selected["code_sha256"] == _read(logs / "v10.json")["code_sha256"]
    assert result["rows"][0]["champion"] == selected["champion"] == "v7a-trader"
    assert result["confirmation"]["passed"] and result["checkpoint"] == "best.pt"
    for key, change in (("champion", dict(wins=1258)), ("heuristic", dict(wins=1275)),
                        ("timing", dict(trade=dict(n=1, p95=50.)))):
        c = result["confirmation"]
        assert not v10.passed(cfg, c | {key: c[key] | change}, name="v7a-trader")
    path = logs / "best.pt"
    expected = parameters(selected["point"])
    assert expected != parameters({})
    portable.export(path, logs / "best.npz")
    for bot in (NeuralBot(path, trades=True), portable.PortableBot(logs / "best.npz")):
        assert bot.model.trade_settings == {"version": 1, **{k: expected[k] for k in TRADE}}
        assert all(getattr(bot.model.search, k) == expected[k] for k in PLAN)
    check_center(path, tmp_path, expected)
