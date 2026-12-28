"""Two of ours at one table: the seatings, separate bots, and how the results are read."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

RIVALS = Path(__file__).parents[2] / "tools/rivals"
sys.path.insert(0, str(RIVALS))
import common

SPEC = importlib.util.spec_from_file_location("two_vs_two", RIVALS / "two_vs_two.py")
T = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(T)


def test_every_pair_of_seats_is_played_once():
    assert common.seatings(1) == [(0,), (1,), (2,), (3,)]
    pairs = common.seatings(2)
    assert len(set(pairs)) == 6 and all(sum(i in p for p in pairs) == 3 for i in range(4))


@pytest.mark.skipif(not common.CHAMPION.exists() or common.native._LIB is None, reason="needs the released model and the compiled library")
def test_two_experts_share_nothing_they_remember():
    a, b = common.brain("expert", True, 0), common.brain("expert", True, 1)
    assert a is not b and a.planner is not b.planner and a.trader.negotiator is not b.trader.negotiator
    assert type(a.trader.negotiator).__name__ == "OfferSearch"
    assert common.brain("expert", True, 0) is a


def test_results_count_boards_and_single_games(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in (dict(seed=1, wins=[True, False]), dict(seed=2, wins=[True, True]))))
    assert T.result(path)["wins"] == 3 and T.result(path)["games"] == 4
    path.write_text("\n".join(json.dumps(r) for r in (dict(seed=1, seat=[0, 1], won=True), dict(seed=1, seat=[0, 2], won=False), dict(won=True))))
    assert sorted(map(len, T.read(path))) == [1, 2] and T.result(path)["wins"] == 2
