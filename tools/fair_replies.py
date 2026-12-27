"""Does Hard win more if it answers other players' offers more carefully, and accepts whatever helps it?

Hard judges an offer on 6 dealt worlds and asks for extra gain when the owner profits too. tools/reply_probe.py suggests that this
refuses many good exchanges. ``FairReplySearch`` uses 24 worlds and accepts any gain above 0.3 points in win chance.

Fixed before the first game:
  * one such seat against three v11a-offers, 600 fresh boards x 4 seats, trades on. One look, at the end.
  * It goes on to the release gate only if it wins at least 26.5%.

    .venv\\Scripts\\python.exe tools/fair_replies.py            # resumes
    .venv\\Scripts\\python.exe tools/fair_replies.py --time     # reply times over 2 separate games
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
from catan.engine import Game, actions as A
from catan.rl import native
from catan.rl.league import Player
from catan.rl.offer_mixed import fair_replies
from catan.rl.release_gate import _CachedTrader
from catan.rl.trading import room_moves
from expert_adaptive import HARD, hard

OUT = ROOT / "runs" / "fair_replies"
SEED = 2_800_000_000_000
TIMING = SEED + 100_000


@lru_cache(None)
def fair() -> _CachedTrader:
    bot = _CachedTrader(Player(HARD, None))
    fair_replies(bot)
    return bot


def play(seed: int, seat: int, spent: list | None = None) -> bool:
    game = Game.new(4, seed=seed, player_trades=True)
    while not game.is_over:
        moves, p = room_moves(game), game.current_player
        start = perf_counter()
        move = moves[0] if len(moves) == 1 else (fair() if p == seat else hard(p)).act(game, moves)
        if spent is not None and p == seat and A.ACCEPT in moves:
            spent.append((1000 * (perf_counter() - start), move == A.ACCEPT))
        game.step(move)
    return game.winner == seat


def match(seed: int, _: None = None) -> dict:
    fair().cache.clear()
    return dict(seed=seed, rows=[play(seed, seat) for seat in range(4)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--time", action="store_true")
    args = parser.parse_args()
    if native._LIB is None:
        raise SystemExit("Run python -m catan.rl.native first")
    if args.time:
        spent: list[tuple[float, bool]] = []
        for seat in range(2):
            play(TIMING + seat, seat, spent)
        ms, taken = np.array(spent).T
        print(json.dumps(dict(n=len(ms), accepted=taken.mean(), p50=np.median(ms), p95=np.quantile(ms, .95), most=max(ms))))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    result = refit.tally("match", refit.spread(range(SEED, SEED + 600), args.workers, OUT / "match.jsonl", match, None))
    result["passed"] = result["rate"] >= .265
    (OUT / "match.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
