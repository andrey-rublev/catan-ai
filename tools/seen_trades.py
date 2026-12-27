"""What would counting cards be worth now that Hard searches for its own trades? An upper bound, before building it.

tools/known_hands.py asked this of v11a-both, which made about one offer per turn by fixed priorities: 26.58%, not worth it.
v11a-offers makes many more offers, and who can pay for them depends on hands that are mostly public knowledge.

One bot here SEES its rivals' resource hands: in its rollouts, in its offers, and in its guesses about who will accept. That is
cheating, so it is an experiment and never a player. Development cards stay dealt at random.

Its reply model is fitted again on what a seeing bot knows, with the collector of tools/offer_data.py on other boards. Otherwise
it would trust its old weights with inputs they never saw.

Fixed before the first game:
  * one seeing v11a-offers against three ordinary v11a-offers, 600 fresh boards x 4 seats, trades on. One look, at the end.
  * Counting is worth building only if the seeing bot wins at least 27%. Real counting gains less than seeing.

    .venv\\Scripts\\python.exe tools/seen_trades.py --workers 28     # collects, fits and plays. Resumes
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from functools import lru_cache
import json
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

import offer_data
import offers as offer_tools
import value_refit as refit
from catan.engine import Game
from catan.rl import (adaptive, endgame, forecast, native, offer_mixed, offers, search, trade_search_value, tree,  # noqa: F401
                      turn_plans)
from catan.rl.league import Player
from catan.rl.offer_mixed import Beliefs
from catan.rl.release_gate import _CachedTrader
from catan.rl.trading import room_moves

OUT = ROOT / "runs" / "seen_trades"
HARD = ROOT / "checkpoints" / "v11a-offers" / "hard.npz"
SEED = 2_810_000_000_000
COLLECT, GAMES = SEED + 100_000, 224

truth = None  # the real state while the seeing bot thinks
_determinize, _deal, _holding = search.determinize, trade_search_value.deal, offers.holding
_early, _sampled, _traded = native._dealt_early, native.sampled, native.traded
_forced = False


def _matches(view) -> bool:
    return (truth is not None and view.player == truth.current_player and list(view.bank) == list(truth.bank)
            and list(view.resource_counts) == [sum(hand) for hand in truth.resources])


def determinize(view, rng, *, like=None):
    world = _determinize(view, rng, like=like)
    if _matches(view):
        world.state.resources = [list(hand) for hand in truth.resources]
    return world


def deal(view, rng):
    """A pending offer. Nothing has changed hands yet, so the hands are still the real ones."""
    world = _deal(view, rng)
    if _matches(view):
        world.state.resources = [list(hand) for hand in truth.resources]
    return world


def sampled(view, *args, **kwargs):
    """The compiled code deals for itself. Sending it finished worlds instead is slower and otherwise the same."""
    global _forced
    _forced = _matches(view)
    try:
        return _sampled(view, *args, **kwargs)
    finally:
        _forced = False


def traded(view, cases, pledged, worlds, rng, end):
    if _matches(view):  # Every card a rival holds is one it is known to hold.
        pledged = [(q, card, n) for q, hand in enumerate(truth.resources) if q != view.player for card, n in enumerate(hand) if n]
    return _traded(view, cases, pledged, worlds, rng, end)


def holding(view, rival, resource, count):
    return float(truth.resources[rival][resource] >= count) if _matches(view) else _holding(view, rival, resource, count)


class _Hands(Random):
    """For MixedFeatures, which draws hands with a seed that names the rival: always the real hand."""

    def __init__(self, seed=None):
        super().__init__(seed)
        self.rival = int(seed.split(":")[4]) if isinstance(seed, str) and seed.startswith("build:") else None

    def sample(self, population, k, **kwargs):
        if truth is None or self.rival is None:
            return super().sample(population, k, **kwargs)
        return [card for card, n in enumerate(truth.resources[self.rival]) for _ in range(n)]


native._dealt_early = lambda view: _forced or _early(view)
native.sampled, native.traded = sampled, traded
trade_search_value.deal, offers.holding, offer_mixed.Random = deal, holding, _Hands
for module in list(sys.modules.values()):
    if getattr(module, "__name__", "").startswith("catan.") and getattr(module, "determinize", None) is _determinize:
        module.determinize = determinize


class see:
    """Real hands are visible inside this block to whoever is to move."""

    def __init__(self, game: Game):
        self.game = game

    def __enter__(self) -> None:
        global truth
        truth = self.game.state

    def __exit__(self, *_) -> None:
        global truth
        truth = None


class _SeeingCollector:
    """offer_data's collector, looking at the real hands whenever it searches."""

    def __init__(self, inner):
        self.inner, self.policy, self.ask, self.game = inner, inner.policy, self, None

    def _wins(self, view, move):
        return self.inner._wins(view, move)

    def _look(self, view):
        self.inner._look(view)

    def gains(self, view, moves):
        return self.inner.gains(view, moves)

    def features(self, view, some):
        with see(self.game):
            return self.inner.ask.features(view, some)


def collect(seed: int) -> dict:
    """offer_data.collect on other boards. Its rows now hold what a seeing bot knows."""
    out = OUT
    search_ = _SeeingCollector(offer_data.collector())

    class Watched(Game):  # The collector needs the running game, which offer_data keeps to itself.
        @classmethod
        def new(cls, *args, **kwargs):
            search_.game = Game.new(*args, **kwargs)
            return search_.game

    offer_data.OUT, offer_data.START = out, COLLECT
    offer_data.collector, offer_data.Game, kept = (lambda: search_), Watched, (offer_data.collector, offer_data.Game)
    try:
        offer_data.collect(seed)
    finally:
        offer_data.collector, offer_data.Game = kept
    return dict(seed=seed, rows=[])


def fit() -> dict:
    """Two logistic models, for Hard's replies and for everybody else's, as in offers2."""
    rows = [r for i in range(GAMES) for r in json.loads((OUT / "data" / f"{COLLECT + i}.json").read_bytes())["records"]]
    x, y, hard = np.array([r[2] for r in rows]), np.array([r[3] for r in rows]), np.array([r[1] == "hard" for r in rows])
    weights = [offer_tools.logistic(x[m], y[m]) for m in (hard, ~hard)]
    loss = lambda w, m: float(np.mean(np.logaddexp(0, np.where(y[m] == 1, -1, 1) * (x[m] @ w))))
    return dict(rows=len(rows), accepted=float(y.mean()), loss=[loss(w, m) for w, m in zip(weights, (hard, ~hard))],
                weights=[w.tolist() for w in weights])


@lru_cache(None)
def seeing() -> _CachedTrader:
    bot = _CachedTrader(Player(HARD, None))
    bot.negotiator.replies.beliefs = Beliefs(np.array(json.loads((OUT / "fit.json").read_text())["weights"]))
    return bot


@lru_cache(None)
def ordinary(seat: int) -> _CachedTrader:
    """One bot per seat, because each remembers how its rivals answered."""
    return _CachedTrader(Player(HARD, None))


def match(seed: int) -> dict:
    wins = []
    for seat in range(4):
        game = Game.new(4, seed=seed, player_trades=True)
        while not game.is_over:
            moves, p = room_moves(game), game.current_player
            if len(moves) == 1:
                move = moves[0]
            elif p == seat:
                with see(game):
                    move = seeing().act(game, moves)
            else:
                move = ordinary(p).act(game, moves)
            game.step(move)
        wins.append(game.winner == seat)
    return dict(seed=seed, rows=wins)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    if native._LIB is None:
        raise SystemExit("Run python -m catan.rl.native first")
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    if not (OUT / "fit.json").exists():
        refit.spread(range(COLLECT, COLLECT + GAMES), args.workers, OUT / "collect.jsonl", collect)
        (OUT / "fit.json").write_text(json.dumps(fit(), indent=1))
        print((OUT / "fit.json").read_text(), flush=True)
    result = refit.tally("match", refit.spread(range(SEED, SEED + 600), args.workers, OUT / "match.jsonl", match))
    result["passed"] = result["rate"] >= .27
    (OUT / "match.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
