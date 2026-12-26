"""What would better offers in player trades be worth? An upper bound, before building them honestly.

Hard answers offers with rollouts, but it finds its own offers with fixed build priorities, at most one trade per turn, none while it
leads and few late in the game. ``catan/rl/offers.py`` values an exchange by the best whole turn after it.

The hard part is knowing who would accept. So first ``sees``: it asks its real rivals, with their real hands, before it offers. That
is cheating, so it is an experiment and never a player. Its own valuation of each exchange uses only public information.

Fixed before the first match game:
  * one ``sees`` against three ordinary v11a-both, 600 fresh boards x 4 seats, trades on. One look, at the end.
  * An honest reply model is worth building only if ``sees`` wins at least 27%.
  * Result, 2026-12-26: 888 of 2,400 = 37.0%. It passed.

Then ``guesses``: the same search with ``ReplyModel``, which estimates the replies from public information. Fixed before its first match game:
  * The model is fitted on real replies from separate games. Whole games are held out to check it.
  * one ``guesses`` against three ordinary v11a-both, 600 other fresh boards x 4 seats, trades on. One look, at the end.
  * It goes on to be made fast enough and to a release gate only if it wins at least 26.5%.
  * Result, 2026-12-26: 736 of 2,400 = 30.7%. It passed, and the app's Expert plays it.

    .venv\\Scripts\\python.exe tools/offers.py collect    # real replies to offers; resumes
    .venv\\Scripts\\python.exe tools/offers.py fit        # writes catan/rl/offer_replies.json
    .venv\\Scripts\\python.exe tools/offers.py count      # offers and trades per game, and time; separate boards
    .venv\\Scripts\\python.exe tools/offers.py match      # resumes; --arm sees repeats the upper bound
    .venv\\Scripts\\python.exe tools/offers.py time       # one pinned core; run it with nothing else running
"""
import argparse
from collections import Counter
import ctypes
from functools import lru_cache
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

import value_refit as refit
from catan.engine import Game, PublicView, actions as A
from catan.rl import native
from catan.rl.league import Player
from catan.rl.offers import REPLIES, OfferSearch, ReplyModel, search_offers
from catan.rl.release_gate import _CachedTrader
from catan.rl.trading import room_moves

OUT = ROOT / "runs" / "offers"
CHAMPION = ROOT / "checkpoints" / "v11a-both" / "hard.npz"
SEEDS = dict(sees=2_720_000_000_000, count=2_721_000_000_000, collect=2_723_000_000_000, guesses=2_724_000_000_000)
NAMES = "one", "log odds of holding", "never held", "benefit / .02", "benefit / .1", "share of deals it helps", "cards given - taken", \
    "offers this turn", "points ahead"
live: Game | None = None  # the real game while the seeing bot thinks


@lru_cache(None)
def hard() -> _CachedTrader:
    return _CachedTrader(Player(CHAMPION, None))


def ask(view: PublicView, offers: list[int]) -> dict[int, dict[int, float]]:
    """Who accepts each offer, from the real rivals."""
    p, out = view.player, {}
    for offer in offers:
        game = live.clone()
        game.step(offer)
        while game.current_player != p:
            moves = room_moves(game)
            game.step(moves[0] if len(moves) == 1 else hard().act(game, moves))
        accepted = game.state.accepted if game.state.pending_offer is not None else ()
        out[offer] = dict.fromkeys(accepted, 1.)
    return out


class Sees(OfferSearch):
    asked = tried = 8


@lru_cache(None)
def trader(arm: str) -> _CachedTrader:
    bot = _CachedTrader(Player(CHAMPION, None))
    if arm == "sees":
        policy = bot.negotiator.policy
        bot.negotiator = Sees(bot.planner, "selective", None, ask)
        bot.negotiator.policy = policy
    else:
        search_offers(bot, fast=arm == "fast")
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


class Collecting(OfferSearch):
    """Asks about random useful offers, records what the real rivals say, and makes one of the offers now and then."""

    def __init__(self, bot, policy, rng: Random):
        super().__init__(bot, "selective", None, ReplyModel(bot, policy, ()))
        self.policy, self.rng, self.rows = policy, rng, []

    def propose(self, view: PublicView, moves: list[int], fallback: int) -> int:
        offers = list(self.gains(view, moves))[:self.asked]
        offers = self.rng.sample(offers, min(4, len(offers)))
        if not offers or self._wins(view, fallback):
            return fallback
        real = ask(view, offers)
        self.rows += [[*map(float, row), q in real[i]] for (i, q), row in self.ask.features(view, offers).items()]
        return offers[0] if self.rng.random() < .5 else fallback


def collect(seed: int) -> dict:
    bot = _CachedTrader(Player(CHAMPION, None))
    bot.negotiator = Collecting(bot.planner, bot.negotiator.policy, Random(f"offers:{seed}"))
    hard().cache.clear()
    play(seed, seed % 4, bot)
    return dict(seed=seed, rows=bot.negotiator.rows)


def logistic(x: np.ndarray, y: np.ndarray, ridge: float = 1.) -> np.ndarray:
    w = np.zeros(x.shape[1])
    for _ in range(30):
        q = 1 / (1 + np.exp(-x @ w))
        w += np.linalg.solve(x.T @ (x * (q * (1 - q))[:, None]) + ridge * np.eye(len(w)), x.T @ (y - q) - ridge * w)
    return w


def fit() -> dict:
    games = sorted((json.loads(line) for line in (OUT / "replies.jsonl").read_text().splitlines()), key=lambda g: g["seed"])
    split = len(games) * 4 // 5
    train, test = (np.array([row for g in part for row in g["rows"]], float) for part in (games[:split], games[split:]))
    w = logistic(train[:, :-1], train[:, -1])
    loss = lambda q, y: float(-np.mean(np.where(y > 0, np.log(q), np.log(1 - q))))
    q, y = 1 / (1 + np.exp(-test[:, :-1] @ w)), test[:, -1]
    plain = [0, 1, 2]  # Holding the cards alone.
    base = 1 / (1 + np.exp(-test[:, plain] @ logistic(train[:, plain], train[:, -1])))
    bins = np.digitize(q, (.05, .1, .2, .4, .6))
    final = logistic(np.concatenate((train, test))[:, :-1], np.concatenate((train, test))[:, -1])
    REPLIES.write_text(json.dumps(dict(weights=[round(float(v), 5) for v in final]), indent=1) + "\n")
    return dict(games=len(games), replies=[len(train), len(test)], accepted=float(y.mean()),
                held_out_loss=dict(rate=loss(np.full(len(y), train[:, -1].mean()), y), cards=loss(base, y), model=loss(q, y)),
                predicted_real_count=[[round(float(q[bins == b].mean()), 3), round(float(y[bins == b].mean()), 3), int((bins == b).sum())]
                                      for b in range(6) if (bins == b).any()],
                weights=dict(zip(NAMES, final.round(3).tolist())))


def match(seed: int, arm: str) -> dict:
    bot = trader(arm)
    hard().cache.clear(), bot.cache.clear()
    return dict(seed=seed, rows=[play(seed, seat, bot) for seat in range(4)])


def counting(seed: int) -> dict:
    row = dict(seed=seed)
    for name, bot in ("hard", hard()), ("guesses", trader("guesses")):
        bot.cache.clear(), hard().cache.clear()
        count, spent, start = Counter(), [], perf_counter()
        won = play(seed, seed % 4, bot, count, spent)
        row[name] = dict(count, won=won, seconds=perf_counter() - start, p95=float(np.percentile(spent, 95)))
    return row


def timing(games: int = 3) -> dict:
    """Milliseconds per decision after the opening, one seat against three Hard AIs, on one core."""
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessAffinityMask.argtypes = ctypes.c_void_p, ctypes.c_size_t
    if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), 1):
        raise SystemExit("Could not pin the process")
    bots = dict(guesses=trader("guesses"), hard=hard())
    spent = {name: [] for name in bots}
    for n in range(games):
        for bot in bots.values():
            bot.cache.clear()
        game = Game.new(4, seed=SEEDS["count"] + 100 + n, player_trades=True)
        while not game.is_over:
            moves = room_moves(game)
            if len(moves) == 1:
                game.step(moves[0])
                continue
            name = "guesses" if game.current_player == n % 4 else "hard"
            start = perf_counter()
            move = bots[name].act(game, moves)
            if game.state.turn:
                spent[name].append(1000 * (perf_counter() - start))
            game.step(move)
    return {k: dict(n=len(v), mean=round(float(np.mean(v)), 1), p95=round(float(np.percentile(v, 95)), 1), slowest=round(max(v), 1))
            for k, v in spent.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("collect", "fit", "count", "match", "time"))
    parser.add_argument("--arm", choices=("guesses", "sees", "fast"), default="guesses")
    parser.add_argument("--games", type=int, default=240, help="games to collect")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if native._LIB is None:
        raise SystemExit("Run python -m catan.rl.native first")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.step == "collect":
        start = SEEDS["collect"]
        rows = refit.spread(range(start, start + args.games), args.workers, OUT / "replies.jsonl", collect)
        print(len(rows), "games,", sum(len(r["rows"]) for r in rows), "replies")
        return
    if args.step == "fit":
        result, name = fit(), "fit"
    elif args.step == "time":
        result, name = timing(), "time"
    elif args.step == "count":
        start = SEEDS["count"] + 100  # The first twelve boards counted ``sees``.
        rows = refit.spread(range(start, start + 12), args.workers, OUT / "count-guesses.jsonl", counting)
        result, name = {arm: {k: round(float(np.mean([r[arm].get(k, 0) for r in rows])), 2)
                              for k in ("offers", "trades", "turns", "seconds", "p95")} for arm in ("hard", "guesses")}, "count-guesses"
    else:
        start, name = SEEDS[args.arm], args.arm
        result = refit.tally("match", refit.spread(range(start, start + 600), args.workers, OUT / f"{name}.jsonl", match, args.arm))
        result["passed"] = bool(result["rate"] >= (.27 if name == "sees" else .265))
    (OUT / f"{name}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
