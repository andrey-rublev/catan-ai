"""Does the reply model of docs/offers.md, fitted on Hard's replies, also fit Medium? A diagnosis, not a match.

One v11a-both makes random useful offers among three Medium bots, on boards of its own. The last quarter of the games is held out from the refit.

    .venv\\Scripts\\python.exe tools/offer_medium.py
"""
import json
from random import Random

import offers as base  # sets the import path
import numpy as np

import value_refit as refit
from catan.bots import HeuristicBot
from catan.rl.league import Player
from catan.rl.offers import REPLIES
from catan.rl.release_gate import _CachedTrader

SEED, GAMES, WORKERS = 2_740_000_000_000, 64, 6


def collect(seed: int) -> dict:
    medium = HeuristicBot()
    base.hard = lambda: medium  # the rivals, both asked and at the table
    bot = _CachedTrader(Player(base.CHAMPION, None))
    bot.negotiator = base.Collecting(bot.planner, bot.negotiator.policy, Random(f"medium:{seed}"))
    base.play(seed, seed % 4, bot)
    return dict(seed=seed, rows=bot.negotiator.rows)


def table(q: np.ndarray, y: np.ndarray) -> dict:
    bins = np.digitize(q, (.05, .1, .2, .4, .6))
    return dict(log_loss=round(float(-np.mean(np.where(y > 0, np.log(q), np.log(1 - q)))), 4),
                predicted_real_count=[[round(float(q[bins == b].mean()), 3), round(float(y[bins == b].mean()), 3), int((bins == b).sum())]
                                      for b in range(6) if (bins == b).any()])


def main() -> None:
    games = refit.spread(range(SEED, SEED + GAMES), WORKERS, base.OUT / "replies-medium.jsonl", collect)
    train, test = (np.array([row for g in games if (g["seed"] >= SEED + GAMES * 3 // 4) == held for row in g["rows"]], float) for held in (False, True))
    chance = lambda w, x: 1 / (1 + np.exp(-x @ w))
    x, y = test[:, :-1], test[:, -1]
    result = dict(replies=[len(train), len(test)], accepted=round(float(y.mean()), 4),
                  rate=table(np.full(len(y), train[:, -1].mean()), y),
                  cards=table(chance(base.logistic(train[:, :3], train[:, -1]), x[:, :3]), y),
                  fitted_on_hard=table(chance(np.array(json.loads(REPLIES.read_text())["weights"]), x), y),
                  fitted_on_medium=table(chance(base.logistic(train[:, :-1], train[:, -1]), x), y))
    (base.OUT / "medium.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
