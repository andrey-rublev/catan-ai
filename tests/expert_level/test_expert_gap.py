"""The arms of tools/expert_gap.py must reach the bot that plays the openings, which keeps its own settings."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]


def test_arms_reach_the_opener():
    gap = pytest.importorskip("expert_gap")
    if not gap.CHAMPION.exists():
        pytest.skip("no installed champion")
    hard, slow = gap.trader("hard").planner, gap.trader("slow").planner
    for bot in (slow, slow.opener):
        assert {k: getattr(bot.config, k) for k in gap.ARMS["slow"]} == gap.ARMS["slow"]
        assert bot.joint is bot.config
    assert hard.opener.config.finalists == 4 and hard.config.plan_worlds == 12
