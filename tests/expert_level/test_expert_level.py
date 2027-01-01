"""Expert must be the bot that won the match in docs/deep_turns.md, and must never pose as it when it cannot search."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from catan.engine import Game, actions as A
from catan.rl import native
from catan.rl.trader_install_config import HARD_ORDER
from catan.rl.trading import room_moves
from catan.server import policies
from catan.server.policies import EXPERT, Policy
from catan.server.room import Config, Room

ROOT = Path(__file__).resolve().parents[2]
CHAMPION = ROOT / "checkpoints" / "v11a-turns" / "hard.npz"
HARD = ROOT / "checkpoints" / HARD_ORDER[0] / "hard.npz"
installed = pytest.mark.skipif(not CHAMPION.exists(), reason="needs v11a-turns")
compiled = pytest.mark.skipif(not HARD.exists() or native._LIB is None,
                              reason="needs the Hard AI and the compiled library")


@installed
@pytest.mark.parametrize("backend", ["torch", "portable"])
def test_plays_the_measured_moves(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    sys.path.insert(0, str(ROOT / "tools"))
    import deep_turns as deep

    file = CHAMPION if backend == "portable" else CHAMPION.with_name("best.pt")
    if backend == "torch":
        pytest.importorskip("torch")
        if not file.exists():
            pytest.skip("needs best.pt")
    monkeypatch.setattr(policies, "candidates", lambda path=None: iter([file]))
    expert, hard = Policy("expert", None), Policy("neural", None)
    assert (expert.kind, expert.backend, expert.search) == ("expert", backend, True)
    plain, deeper = asdict(hard.bot.planner.config), asdict(expert.bot.planner.config)
    assert deeper == plain | EXPERT and plain != deeper

    measured, fast, checked = deep.trader("huge"), deep.trader("fast"), 0
    measured.cache.clear(), fast.cache.clear()
    game = Game.new(4, seed=2_569_000_000_101)
    while checked < 12:
        moves = room_moves(game)
        if len(moves) > 1 and game.state.turn > 20:
            assert expert.choose(game) == measured.act(game, moves)
            checked += 1
        game.step(moves[0] if len(moves) == 1 else fast.act(game, moves))


@compiled
@pytest.mark.parametrize("backend", ["torch", "portable"])
def test_searches_its_own_offers_when_players_trade(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The bot that won the match in docs/settings_screen.md, move for move."""
    sys.path.insert(0, str(ROOT / "tools"))
    import expert_check
    from catan.rl.portable import PortableBot

    file = HARD if backend == "portable" else HARD.with_name("best.pt")
    if backend == "torch":
        pytest.importorskip("torch")
        if not file.exists():
            pytest.skip("needs best.pt")
    monkeypatch.setattr(policies, "candidates", lambda path=None: iter([file]))
    expert, measured, checked = Policy("expert", None, trades=True), expert_check.expert(HARD, True), 0
    hard = PortableBot(HARD, trades=True)
    assert (expert.kind, expert.backend) == ("expert", backend)
    game = Game.new(4, seed=2_722_000_000_010, player_trades=True)
    made = 0
    while checked < 25 or not made:
        moves = room_moves(game)
        if len(moves) > 1 and game.state.turn > 12 and game.state.turn_player == 0 == game.current_player:
            move = measured.act(game, moves)
            assert expert.choose(game) == move
            checked, made = checked + 1, made + (move >= A.OFFER)
        else:
            move = moves[0] if len(moves) == 1 else hard.act(game, moves)
        game.step(move)


@installed
def test_plays_as_hard_without_the_compiled_library(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(policies, "candidates", lambda path=None: iter([CHAMPION]))
    monkeypatch.setattr(native, "_LIB", None)
    assert Policy("expert", None, trades=True).kind == "neural"
    assert Policy("expert", None).kind == "expert"


def test_a_model_without_whole_turns_plays_as_hard(monkeypatch: pytest.MonkeyPatch) -> None:
    from catan.rl.search import SearchConfig

    planner = SimpleNamespace(config=SearchConfig())
    monkeypatch.setitem(sys.modules, "catan.rl.agent",
                        SimpleNamespace(NeuralBot=lambda *a, **k: SimpleNamespace(planner=planner)))
    monkeypatch.setattr(policies, "candidates", lambda path=None: iter([Path("best.pt")]))
    assert Policy("expert", None).kind == "neural"
    assert planner.config == SearchConfig()


def test_missing_model_or_custom_island_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    room = Room(Config(seats=["human", "expert", "random"], seed=3, island="woodland"), "TEST", 3)
    assert room.message(0)["seats"][1] == "heuristic" and room.message(0)["requested"][1] == "expert"
    monkeypatch.setattr(policies, "candidates", lambda path=None: iter([]))
    room = Room(Config(seats=["human", "expert", "random", "random"], seed=3), "TEST", 3)
    assert room.message(0)["seats"][1] == "heuristic" and room.message(0)["backends"][1] is None


@compiled
def test_room_saves_and_reloads(tmp_path: Path) -> None:
    room = Room(Config(seats=["expert", "random", "random", "random"], seed=4), "TEST", 4)
    for _ in range(40):
        room.advance(room.policies[room.game.current_player].choose(room.game))
    room.save(tmp_path)
    again = Room.load(tmp_path / "TEST.json")
    assert again.message(None) == room.message(None) and again.policies[0].kind == "expert"
    assert json.loads((tmp_path / "TEST.json").read_text())["config"]["seats"][0] == "expert"
