"""Does Expert get stronger if its slow offer search also adapts to each rival, as Hard's quick one does?

Today's Expert searches slowly but estimates replies with a model fitted on Hard rivals only. ``SlowMixedSearch`` gives it the reply
model of v11a-offers, which updates its belief about each rival from that rival's public answers.

Fixed before the first game, and before the result of tools/expert_adaptive.py was known:
  * one new Expert against three v11a-offers, 600 fresh boards x 4 seats, trades on. One look, at the end.
  * It becomes the app's Expert only if it wins at least 26.5%, its 95% Wilson interval lies above 25%, and it wins more games
    than today's Expert won in runs/expert_adaptive/match.json, on other boards.

    .venv\\Scripts\\python.exe tools/expert_mixed.py            # resumes
    .venv\\Scripts\\python.exe tools/expert_mixed.py --time     # decision times over 2 separate games
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

import value_refit as refit
from catan.engine import Game
from catan.rl import native
from catan.rl.league import Player
from catan.rl.offer_mixed import slow_offers
from catan.rl.release_gate import _CachedTrader
from catan.rl.trading import room_moves
from expert_adaptive import HARD, OUT as BEFORE, hard

OUT = ROOT / "runs" / "expert_mixed"
SEED = 2_780_000_000_000
TIMING = SEED + 100_000


@lru_cache(None)
def expert() -> _CachedTrader:
    bot = _CachedTrader(Player(HARD, None))
    slow_offers(bot)
    return bot


def play(seed: int, seat: int, spent: list | None = None) -> bool:
    game = Game.new(4, seed=seed, player_trades=True)
    while not game.is_over:
        moves, p = room_moves(game), game.current_player
        start = perf_counter()
        move = moves[0] if len(moves) == 1 else (expert() if p == seat else hard(p)).act(game, moves)
        if spent is not None and p == seat and len(moves) > 1:
            spent.append(1000 * (perf_counter() - start))
        game.step(move)
    return game.winner == seat


def match(seed: int, _: None = None) -> dict:
    expert().cache.clear()
    return dict(seed=seed, rows=[play(seed, seat) for seat in range(4)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--time", action="store_true")
    args = parser.parse_args()
    if native._LIB is None:
        raise SystemExit("Run python -m catan.rl.native first")
    if args.time:
        spent: list[float] = []
        for seat in range(2):
            play(TIMING + seat, seat, spent)
        print(json.dumps(dict(n=len(spent), p50=np.median(spent), p95=np.quantile(spent, .95), most=max(spent))))
        return
    before = json.loads((BEFORE / "match.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    result = refit.tally("match", refit.spread(range(SEED, SEED + 600), args.workers, OUT / "match.jsonl", match, None))
    result["passed"] = bool(result["rate"] >= .265 and result["wilson"][0] > .25 and result["rate"] > before["rate"])
    (OUT / "match.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
