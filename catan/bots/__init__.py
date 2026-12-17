"""Baseline policies. Import play_match separately from catan.bots.arena."""
from .base import Bot, RandomBot
from .heuristic import HeuristicBot, HeuristicWeights

__all__ = ["Bot", "RandomBot", "HeuristicBot", "HeuristicWeights"]
