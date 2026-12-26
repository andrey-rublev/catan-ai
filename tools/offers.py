"""What would better offers in player trades be worth? An upper bound, before building them honestly.

Hard answers offers with rollouts, but it finds its own offers with fixed build priorities, at most one trade per turn, none while it
leads and few late in the game. ``catan/rl/offers.py`` values an exchange by the best whole turn after it.

The hard part is knowing who would accept. So first ``sees``: it asks its real rivals, with their real hands, before it offers. That
is cheating, so it is an experiment and never a player. Its own valuation of each exchange uses only public information.

Fixed before the first match game:
  * one ``sees`` against three ordinary v11a-both, 600 fresh boards x 4 seats, trades on. One look, at the end.
  * An honest reply model is worth building only if ``sees`` wins at least 27%.

    .venv\\Scripts\\python.exe tools/offers.py --count      # offers and trades per game, and time; separate boards
    .venv\\Scripts\\python.exe tools/offers.py              # resumes
"""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

import value_refit as refit
from catan.engine import Game, PublicView, actions as A
from catan.rl import native
from catan.rl.league import Player
from catan.rl.offers import OfferSearch
from catan.rl.release_gate import _CachedTrader
from catan.rl.trading import room_moves

OUT = ROOT / "runs" / "offers"
CHAMPION = ROOT / "checkpoints" / "v11a-both" / "hard.npz"
SEED, COUNT_SEED = 2_720_000_000_000, 2_721_000_000_000
live: Game | None = None  # the real game while the seeing bot thinks


@lru_cache(None)
def hard() -> _CachedTrader:
    return _CachedTrader(Player(CHAMPION, None))


def ask(view: PublicView, offer: int) -> tuple[int, ...]:
    """Who accepts, from the real rivals."""
    game, p = live.clone(), view.player
    game.step(offer)
    while game.current_player != p:
        moves = room_moves(game)
        game.step(moves[0] if len(moves) == 1 else hard().act(game, moves))
    return tuple(game.state.accepted) if game.state.pending_offer is not None else ()


@lru_cache(None)
def seeing() -> _CachedTrader:
    bot = _CachedTrader(Player(CHAMPION, None))
    old = bot.negotiator
    bot.negotiator = OfferSearch(bot.planner, "selective", None, ask)
    bot.negotiator.policy = old.policy
    return bot


def play(seed: int, seat: int, focal: _CachedTrader, count: Counter | None = None, spent: list | None = None) -> bool:
    global live
    game = live = Game.new(4, seed=seed, player_trades=True)
    while not game.is_over:
        moves = room_moves(game)
        ours = game.current_player == seat
        start = perf_counter()
        move = moves[0] if len(moves) == 1 else (focal if ours else hard()).act(game, moves)
        if ours and count is not None:
            if len(moves) > 1:
                spent.append(1000 * (perf_counter() - start))
            count["offers"] += A.OFFER <= move < A.DECLINE
            count["trades"] += A.CONFIRM <= move < A.CONFIRM + 4
            count["turns"] += move == A.END_TURN
        game.step(move)
    return game.winner == seat


def match(seed: int) -> dict:
    hard().cache.clear(), seeing().cache.clear()
    return dict(seed=seed, rows=[play(seed, seat, seeing()) for seat in range(4)])


def counting(seed: int) -> dict:
    row = dict(seed=seed)
    for name, bot in ("hard", hard()), ("sees", seeing()):
        hard().cache.clear(), seeing().cache.clear()
        count, spent, start = Counter(), [], perf_counter()
        won = play(seed, seed % 4, bot, count, spent)
        row[name] = dict(count, won=won, seconds=perf_counter() - start, p95=float(np.percentile(spent, 95)))
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if native._LIB is None:
        raise SystemExit("Run python -m catan.rl.native first")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.count:
        rows = refit.spread(range(COUNT_SEED, COUNT_SEED + 12), args.workers, OUT / "count.jsonl", counting)
        print(json.dumps({name: {k: round(float(np.mean([r[name].get(k, 0) for r in rows])), 2)
                                 for k in ("offers", "trades", "turns", "won", "seconds", "p95")} for name in ("hard", "sees")}, indent=1))
        return
    result = refit.tally("match", refit.spread(range(SEED, SEED + 600), args.workers, OUT / "sees.jsonl", match))
    result["passed"] = bool(result["rate"] >= .27)
    (OUT / "sees.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
