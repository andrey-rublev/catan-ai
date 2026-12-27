"""The seeing bot of tools/seen_trades.py really uses the real hands, and nobody else is affected."""
from pathlib import Path
import subprocess
import sys

import pytest

from catan.rl import native

HARD = Path("checkpoints/v11a-offers/hard.npz")

# In a process of its own, because the tool replaces how hands are dealt.
SCRIPT = """
import sys
sys.path[:0] = ["tools"]
from random import Random
import numpy as np
import seen_trades as tool
from catan.bots import HeuristicBot
from catan.engine import Game, actions as A
from catan.rl import native, offers, search, turn_plans
from catan.rl.offers import settled
from catan.rl.trade_search_value import terms
from catan.rl.trading import room_moves

checked = changed = 0
game, medium = Game.new(seed=tool.SEED + 200_000, player_trades=True), HeuristicBot()
bot = tool.ordinary(0)
while not game.is_over and checked < 25:
    moves = room_moves(game)
    s, p = game.state, game.current_player
    view = s.public_view(p)
    if s.turn > 12 and s.pending_offer is None and moves[-1] >= A.OFFER:
        q = max((q for q in range(4) if q != p), key=view.resource_counts.__getitem__)
        offer = next(i for i in moves if i >= A.OFFER)
        _, _, t, m = terms(offer)
        case = native.Case(q, terms(offer), [((), True)], p, (p,))
        go = lambda: native.traded(settled(view), [case], (), 40, Random(1), s.turn + 4)[0][:, 0]
        blind = go()
        with tool.see(game):
            seen = go()
            world = search.determinize(view, Random(2))
            assert world.state.resources == s.resources
            assert offers.holding(view, q, t, m) == (s.resources[q][t] >= m)
            line = [((A.END_TURN,), False)]
            _, a, x = native.sampled(view, line, 4, Random(3), s.turn + 4)
        _, b, y = native.sampled(view, line, 4, Random(3), s.turn + 4)
        assert all(seen == -3) if s.resources[q][t] < m else all(seen != -3)
        changed += bool((blind == -3).any() != (seen == -3).any()) or x.shape != y.shape or not np.array_equal(x, y)
        assert tool.truth is None and np.array_equal(go(), blind)
        checked += 1
    game.step(medium.act(game, moves))
assert checked == 25 and changed > 5, (checked, changed)
"""


@pytest.mark.skipif(native._LIB is None or not HARD.exists(), reason="needs native Hard")
def test_only_the_seeing_bot_knows_the_hands() -> None:
    done = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
