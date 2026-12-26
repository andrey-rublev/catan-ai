"""The seeing bot of tools/known_hands.py must really see the hands, and only while it thinks."""
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
if not (ROOT / "checkpoints" / "v11a-both" / "hard.npz").exists():
    pytest.skip("needs v11a-both", allow_module_level=True)

CODE = """
import sys; sys.path[:0] = [r'{root}', r'{root}/tools']
from random import Random
import known_hands as k
from catan.bots import HeuristicBot
from catan.engine import Game
from catan.rl import native, turn_plans
from catan.rl.trading import room_moves

if native._LIB is None: sys.exit(5)
game, rival, hard, seeing = Game.new(4, seed=5, player_trades=True), HeuristicBot(), k.trader('hard'), k.trader('seeing')
calls = changed = 0
while calls < 25:
    moves = room_moves(game)
    if len(moves) > 1 and game.state.turn > 24 and game.state.pending_offer is None:
        view = game.state.public_view(game.current_player)
        k.truth = game.state
        assert turn_plans.determinize(view, Random(1)).state.resources == game.state.resources
        k.truth = None
        assert not native._dealt_early(view)
        calls += 1
        before = [list(h) for h in game.state.resources]
        changed += k.see(seeing, game, moves) != hard.act(game, moves)
        assert k.truth is None and game.state.resources == before
    game.step(rival.act(game, moves) if len(moves) > 1 else moves[0])
    assert not game.is_over
print('changed', changed)
"""


def test_sees_only_while_thinking() -> None:
    done = subprocess.run([sys.executable, "-c", CODE.format(root=ROOT.as_posix())], capture_output=True, text=True, timeout=120)
    if done.returncode == 5:
        pytest.skip("needs the compiled library")
    assert done.returncode == 0, done.stderr
