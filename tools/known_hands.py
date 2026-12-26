"""What would counting cards be worth? An upper bound, before building it.

Hard deals its rivals' resource cards at random in every simulated world. It uses only the bank and the size of each hand. But
production, building, bank trades and player trades are public, so a careful player knows most of every hand; only thefts between
others are partly hidden. Counting needs a public history in the engine, the app and the matches, so first the most it could give.

One bot here SEES its rivals' resource hands in its simulations. That is cheating, so it is an experiment and never a player. Its
development cards stay dealt at random, and so do hands after a trade that is only being considered.

Fixed before the first game:
  * one seeing v11a-both against three ordinary v11a-both, 600 fresh boards x 4 seats, trades on.
  * Counting is worth building only if the seeing bot wins at least 27%. Real counting gains less than seeing. One look, at the end.

    .venv\\Scripts\\python.exe tools/known_hands.py --workers 7     # resumes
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
from catan.rl import (adaptive, endgame, forecast, native, search, trade_search_value, tree,  # noqa: F401
                      turn_plans)
from catan.rl.league import Player
from catan.rl.release_gate import _CachedTrader
from catan.rl.trading import room_moves

OUT = ROOT / "runs" / "known_hands"
CHAMPION = ROOT / "checkpoints" / "v11a-both" / "hard.npz"
SEED = 2_660_100_000_000

_deal, _early = search.determinize, native._dealt_early
truth = None  # the real state while the seeing bot thinks


def _matches(view) -> bool:
    return (truth is not None and view.player == truth.current_player and list(view.bank) == list(truth.bank)
            and list(view.resource_counts) == [sum(hand) for hand in truth.resources])


def deal(view, rng, *, like=None):
    world = _deal(view, rng, like=like)
    if _matches(view):
        world.state.resources = [list(hand) for hand in truth.resources]
    return world


# The compiled code deals for itself. Sending it finished worlds instead is slower and otherwise the same.
native._dealt_early = lambda view: _matches(view) or _early(view)
for module in list(sys.modules.values()):
    if getattr(module, "__name__", "").startswith("catan.") and getattr(module, "determinize", None) is _deal:
        module.determinize = deal


@lru_cache(None)
def trader(name: str) -> _CachedTrader:
    return _CachedTrader(Player(CHAMPION, None))


def see(bot: _CachedTrader, game: Game, moves: list[int]) -> int:
    """No cache here: equal public views can hide different hands."""
    global truth
    truth = game.state
    try:
        bot.cache.clear()
        return bot.act(game, moves)
    finally:
        truth = None


def match(seed: int) -> dict:
    seeing, hard, wins = trader("seeing"), trader("hard"), []
    hard.cache.clear()
    for seat in range(4):
        game = Game.new(4, seed=seed, player_trades=True)
        while not game.is_over:
            moves = room_moves(game)
            if len(moves) == 1:
                game.step(moves[0])
            elif game.current_player == seat:
                game.step(see(seeing, game, moves))
            else:
                game.step(hard.act(game, moves))
        wins.append(game.winner == seat)
    return dict(seed=seed, rows=wins)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--boards", type=int, default=600)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    if native._LIB is None:
        raise SystemExit("Run python -m catan.rl.native first")
    OUT.mkdir(parents=True, exist_ok=True)
    done = refit.spread(range(SEED, SEED + args.boards), args.workers, OUT / "match.jsonl", match)
    result = refit.tally("match", done)
    result["passed"] = args.boards == 600 and result["rate"] >= .27
    (OUT / "match.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
