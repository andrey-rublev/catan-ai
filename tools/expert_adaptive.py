"""Is Expert still stronger than Hard, now that Hard (v11a-offers) also searches for its own trade offers?

Expert keeps its slower search and its full lists, but not Hard's reply model, which adapts to each rival. Against three v11a-both
Expert won 30.7% and the new Hard 28.3%, on different boards. They have never met.

Fixed before the first game:
  * one Expert, as the app plays it with trades on, against three v11a-offers, 600 fresh boards x 4 seats. One look, at the end.
  * Expert stays a level above Hard if it wins at least 26.5% and its 95% Wilson interval lies above 25%.
    Otherwise the app and README must not promise more than Hard.

    .venv\\Scripts\\python.exe tools/expert_adaptive.py      # resumes
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import value_refit as refit
from catan.engine import Game
from catan.rl import native
from catan.rl.league import Player
from catan.rl.offers import search_offers
from catan.rl.release_gate import _CachedTrader
from catan.rl.trading import room_moves

OUT = ROOT / "runs" / "expert_adaptive"
HARD = ROOT / "checkpoints" / "v11a-offers" / "hard.npz"
SEED = 2_770_000_000_000


@lru_cache(None)
def expert() -> _CachedTrader:
    bot = _CachedTrader(Player(HARD, None))
    search_offers(bot)
    return bot


@lru_cache(None)
def hard(seat: int) -> _CachedTrader:
    """One bot per seat, because each remembers how its rivals answered."""
    return _CachedTrader(Player(HARD, None))


def match(seed: int, _: None = None) -> dict:
    expert().cache.clear()
    wins = []
    for seat in range(4):
        game = Game.new(4, seed=seed, player_trades=True)
        while not game.is_over:
            moves, p = room_moves(game), game.current_player
            game.step(moves[0] if len(moves) == 1 else (expert() if p == seat else hard(p)).act(game, moves))
        wins.append(game.winner == seat)
    return dict(seed=seed, rows=wins)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if native._LIB is None:
        raise SystemExit("Run python -m catan.rl.native first")
    OUT.mkdir(parents=True, exist_ok=True)
    result = refit.tally("match", refit.spread(range(SEED, SEED + 600), args.workers, OUT / "match.jsonl", match, None))
    result["passed"] = bool(result["rate"] >= .265 and result["wilson"][0] > .25)
    (OUT / "match.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
