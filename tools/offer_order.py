"""What could Hard gain by planning all three offers of a turn, instead of making each as if it were the last?

Four v11a-offers play. At each of their proposals, the best order of the offers still allowed is compared with today's choice followed by the
best order of the rest, using the bot's own expected gains and chances of a deal. Refusals are treated as independent of each other.
Both the gains and the best of many orders are optimistic, so the result is closer to an upper bound than to what a match would show.

    .venv\\Scripts\\python.exe tools/offer_order.py    # about a minute with 6 workers
"""
import argparse
from itertools import permutations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

import value_refit as refit
from catan.engine import Game, actions as A
from catan.rl import native
from catan.rl.league import Player
from catan.rl.offer_mixed import MixedOfferSearch
from catan.rl.release_gate import _CachedTrader
from catan.rl.trading import room_moves
from expert_adaptive import HARD

OUT = ROOT / "runs" / "offer_order"
SEED = 2_850_000_100_000


def plan(options: list[tuple[int, float, float]], left: int) -> tuple[float, tuple[int, ...]]:
    """The best order of at most ``left`` offers (offer, expected gain, chance of no deal), each made only if those before it failed."""
    best = 0., ()
    for order in permutations(options, min(left, len(options))):
        total, reached = 0., 1.
        for _, gain, none in order:
            total += reached * gain
            reached *= none
        if total > best[0]:
            best = total, tuple(i for i, _, _ in order)
    return best


class Watched(MixedOfferSearch):
    """Moves almost as Hard does (five offers are compared, and the first three useful ones count), and notes what planning would add."""
    tried = 5
    noted: list

    def choose(self, view, options):
        usual = max(options[:3], key=lambda x: x[1])
        left = A.MAX_OFFERS - len(view.offers)
        value, order = plan(options, left)
        rest, _ = plan([x for x in options if x is not usual], left - 1)
        self.noted.append((order[0] != usual[0], float(value - usual[1] - usual[2] * rest)))
        return usual[0]


def count(seed: int, _: None = None) -> dict:
    noted: list = []
    bots = [_CachedTrader(Player(HARD, None)) for _ in range(4)]
    for bot in bots:
        bot.negotiator = Watched(bot.planner, bot.negotiator.policy)
        bot.negotiator.noted = noted
    game, proposals, deals = Game.new(4, seed=seed, player_trades=True), 0, 0
    while not game.is_over:
        moves = room_moves(game)
        move = moves[0] if len(moves) == 1 else bots[game.current_player].act(game, moves)
        proposals += A.OFFER <= move < A.DECLINE
        deals += move >= A.CONFIRM
        game.step(move)
    return dict(seed=seed, rows=noted, proposals=proposals, deals=deals)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=int, default=30)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if native._LIB is None:
        raise SystemExit("Run python -m catan.rl.native first")
    OUT.mkdir(parents=True, exist_ok=True)
    games = refit.spread(range(SEED, SEED + args.games), args.workers, OUT / "count.jsonl", count, None)
    seats = 4 * len(games)
    each = np.array([[100 * sum(x[1] for x in g["rows"]) / 4, sum(x[0] for x in g["rows"]) / 4] for g in games])
    result = dict(games=len(games), offers=sum(g["proposals"] for g in games) / seats, deals=sum(g["deals"] for g in games) / seats,
                  changed=each[:, 1].mean(), points=each[:, 0].mean(), points_ci95=1.96 * each[:, 0].std(ddof=1) / len(games) ** .5)
    (OUT / "count.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
