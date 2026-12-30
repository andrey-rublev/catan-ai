"""tools/expert_check.py must measure the app's own Expert, and a new trade limit must stay on our side of the table."""
from dataclasses import asdict
from pathlib import Path
import sys

import pytest

from catan.engine import Game
from catan.rl import native
from catan.rl.trading import room_moves
from catan.server import policies

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
check = pytest.importorskip("expert_check")
pytestmark = pytest.mark.skipif(native._LIB is None or not all(p.exists() for p in check.ARMS.values()),
                                reason="needs both Hard files and the compiled library")


def app(path: Path, trades: bool, monkeypatch: pytest.MonkeyPatch) -> policies.Policy:
    monkeypatch.setattr(policies, "candidates", lambda _=None: iter([path]))
    found = policies.Policy("expert", None, trades=trades)
    assert (found.kind, found.backend) == ("expert", "portable")
    return found


@pytest.mark.parametrize("trades", [True, False])
@pytest.mark.parametrize("arm", ["today", "new"])
def test_plays_as_the_app(arm: str, trades: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    theirs, ours = app(check.ARMS[arm], trades, monkeypatch), check.expert(check.ARMS[arm], trades)
    assert check.TURNS == policies.EXPERT
    assert asdict(theirs.bot.planner.config) == asdict(ours.planner.config)
    game, checked = Game.new(4, seed=2_881_950_000_001, player_trades=trades), 0
    while checked < 10 and not game.is_over:
        moves = room_moves(game)
        move = moves[0] if len(moves) == 1 else ours.act(game, moves)
        if len(moves) > 1 and game.state.turn > 16:
            assert theirs.choose(game) == move
            checked += 1
        game.step(move)
    assert checked == 10


def test_the_new_limit_is_only_ours() -> None:
    search = check.expert(check.NEXT, True).trader.negotiator
    assert (search.policy.limit, search.ask.policy.limit) == (9, 8)
    search = check.expert(check.TODAY, True).trader.negotiator
    assert search.policy == search.ask.policy and search.policy.limit == 8
