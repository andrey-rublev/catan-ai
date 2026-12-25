"""Expert must be the bot that won the match in docs/deep_turns.md, and must never pose as it when it cannot search."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from catan.engine import Game
from catan.server import policies
from catan.server.policies import EXPERT, Policy
from catan.server.room import Config, Room

ROOT = Path(__file__).resolve().parents[2]
CHAMPION = ROOT / "checkpoints" / "v11a-turns" / "hard.npz"
installed = pytest.mark.skipif(not CHAMPION.exists(), reason="needs v11a-turns")


@installed
@pytest.mark.parametrize("backend", ["torch", "portable"])
def test_plays_the_measured_moves(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    sys.path.insert(0, str(ROOT / "tools"))
    import deep_turns as deep
    from catan.rl.trading import room_moves

    file = CHAMPION if backend == "portable" else CHAMPION.with_name("best.pt")
    if backend == "torch":
        pytest.importorskip("torch")
        if not file.exists():
            pytest.skip("needs best.pt")
    monkeypatch.setattr(policies, "candidates", lambda path=None: iter([file]))
    expert, hard = Policy("expert", None, trades=True), Policy("neural", None, trades=True)
    assert (expert.kind, expert.backend, expert.search) == ("expert", backend, True)
    plain, deeper = asdict(hard.bot.planner.config), asdict(expert.bot.planner.config)
    assert deeper == plain | EXPERT and plain != deeper

    measured, fast, checked = deep.trader("huge"), deep.trader("fast"), 0
    measured.cache.clear(), fast.cache.clear()
    game = Game.new(4, seed=2_569_000_000_101, player_trades=True)
    while checked < 12:
        moves = room_moves(game)
        if len(moves) > 1 and game.state.turn > 20:
            assert expert.choose(game) == measured.act(game, moves)
            checked += 1
        game.step(moves[0] if len(moves) == 1 else fast.act(game, moves))


def test_a_model_without_whole_turns_plays_as_hard(monkeypatch: pytest.MonkeyPatch) -> None:
    from catan.rl.search import SearchConfig

    planner = SimpleNamespace(config=SearchConfig())
    monkeypatch.setitem(sys.modules, "catan.rl.agent",
                        SimpleNamespace(NeuralBot=lambda *a, **k: SimpleNamespace(planner=planner)))
    monkeypatch.setattr(policies, "candidates", lambda path=None: iter([Path("best.pt")]))
    assert Policy("expert", None).kind == "neural"
    assert planner.config == SearchConfig()


def test_missing_model_or_small_table_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    room = Room(Config(seats=["human", "expert", "random"], seed=3), "TEST", 3)
    assert room.message(0)["seats"][1] == "heuristic" and room.message(0)["requested"][1] == "expert"
    monkeypatch.setattr(policies, "candidates", lambda path=None: iter([]))
    room = Room(Config(seats=["human", "expert", "random", "random"], seed=3), "TEST", 3)
    assert room.message(0)["seats"][1] == "heuristic" and room.message(0)["backends"][1] is None


@installed
def test_room_saves_and_reloads(tmp_path: Path) -> None:
    room = Room(Config(seats=["expert", "random", "random", "random"], seed=4), "TEST", 4)
    for _ in range(40):
        room.advance(room.policies[room.game.current_player].choose(room.game))
    room.save(tmp_path)
    again = Room.load(tmp_path / "TEST.json")
    assert again.message(None) == room.message(None) and again.policies[0].kind == "expert"
    assert json.loads((tmp_path / "TEST.json").read_text())["config"]["seats"][0] == "expert"
