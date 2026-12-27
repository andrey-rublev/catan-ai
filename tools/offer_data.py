"""Collect actual public offers, fit and check mixed-rival reply models."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from random import Random
import sys

import offers as base
import numpy as np
from catan.bots import HeuristicBot
from catan.bots.styles import STYLES
from catan.engine import Game, actions as A
from catan.rl.offer_mixed import Beliefs, MIXED, MixedFeatures
from catan.rl.offers import FastOfferSearch
from catan.rl.trading import room_moves
from catan.rl.v7 import save_json

ROOT = base.ROOT
OUT = ROOT / "runs/offers2"
START = 2_750_000_000_000
KINDS = ("hard", "medium", *STYLES)
GAMES, TRAIN = 224, 168


@lru_cache(None)
def collector() -> FastOfferSearch:
    bot = base.hard()
    rows = MixedFeatures(bot.planner, bot.negotiator.policy, ())
    return FastOfferSearch(bot.planner, "selective", None, rows)


def collect(seed: int) -> None:
    path = OUT / "data" / f"{seed}.json"
    if path.exists():
        return
    rng = Random(seed)
    search = collector()
    base.hard().cache.clear()
    p = seed % 4
    kinds = {(p + j + 1) % 4: KINDS[(seed - START + j) % 7] for j in range(3)}
    rivals = {q: base.hard() if k == "hard" else STYLES.get(k, HeuristicBot)() for q, k in kinds.items()}
    game = Game.new(seed=seed, player_trades=True)
    focal = HeuristicBot(propose=False)
    records = []
    pending = {}
    while not game.is_over:
        moves = room_moves(game)
        q = game.current_player
        if q != p:
            action = rivals[q].act(game, moves) if len(moves) > 1 else moves[0]
            if game.state.pending_offer is not None and game.state.turn_player == p and q in pending:
                records.append([q, kinds[q], pending[q], int(action == A.ACCEPT)])
        else:
            action = focal.act(game, moves)
            if game.state.pending_offer is None and moves[-1] >= A.OFFER:
                view = game.state.public_view(p)
                if view.visible_vp[p] < search.policy.limit and not search._wins(view, action):
                    search._look(view)
                    offers = list(search.gains(view, moves))[:10]
                    if offers:
                        action = rng.choice(offers)
                        pending = {r: x.tolist() for (_, r), x in search.ask.features(view, [action]).items()}
        game.step(action)
    save_json(dict(seed=seed, records=records), path)


def interval(point: float, samples: np.ndarray) -> list[float]:
    return [float(point), *np.nanpercentile(samples, [2.5, 97.5]).tolist()]


def fit() -> None:
    games = [json.loads((OUT / "data" / f"{START + i}.json").read_bytes())["records"] for i in range(GAMES)]
    train = [row for game in games[:TRAIN] for row in game]
    x = np.array([r[2] for r in train])
    y = np.array([r[3] for r in train])
    hard = np.array([r[1] == "hard" for r in train])
    models = dict(pooled=np.array([base.logistic(x, y)]),
                  adaptive=np.array([base.logistic(x[m], y[m]) for m in (hard, ~hard)]))
    size = GAMES - TRAIN
    draws = np.random.default_rng(START + 300000).integers(size, size=(4000, size))
    report, means = {}, {}
    for name, weights in models.items():
        # Per game and kind, accumulate loss, then predicted and observed bin sums.
        stats = np.zeros((size, len(KINDS), 5, 4))
        for j, game in enumerate(games[TRAIN:]):
            beliefs = Beliefs(weights)
            for seat, kind, features, label in game:
                pred, probs = beliefs.predict(seat, np.array(features))
                beliefs.update(seat, probs, bool(label))
                b = np.searchsorted([.05, .2, .4, .6], pred, side="right")
                loss = -np.log(pred if label else 1 - pred)
                stats[j, KINDS.index(kind), b] += [1, pred, label, loss]
        total = stats.sum(0)
        samples = np.stack([np.bincount(d, minlength=size) for d in draws]) @ stats.reshape(size, -1)
        samples = samples.reshape(-1, *total.shape)
        losses = total.sum(1)[:, 3] / total.sum(1)[:, 0]
        boot = samples.sum(2)[:, :, 3] / samples.sum(2)[:, :, 0]
        means[name] = boot.mean(1)
        report[name] = dict(mean=interval(losses.mean(), means[name]))
        for k, kind in enumerate(KINDS):
            bins = {}
            for b, (n, predicted, real, _) in enumerate(total[k]):
                if n:
                    draws_n = samples[:, k, b, 0]
                    denom = np.where(draws_n > 0, draws_n, np.nan)
                    bins[b] = [int(n), interval(predicted / n, samples[:, k, b, 1] / denom),
                               interval(real / n, samples[:, k, b, 2] / denom)]
            report[name][kind] = dict(loss=interval(losses[k], boot[:, k]), bins=bins)
    choice = min(models, key=lambda k: report[k]["mean"][0])
    result = dict(train=len(train), test=int(total[..., 0].sum()), choice=choice, models=report,
                  difference=interval(report["adaptive"]["mean"][0] - report["pooled"]["mean"][0],
                                      means["adaptive"] - means["pooled"]))
    save_json(result, OUT / "fit.json")
    MIXED.write_text(json.dumps(dict(model=choice, weights=models[choice].tolist()), indent=2) + "\n")
    print(choice, result["train"], result["test"], result["difference"])
    for k in ("mean", *KINDS):
        print(k, *(report[m][k] if k == "mean" else report[m][k]["loss"] for m in models))


if __name__ == "__main__" and sys.argv[1] == "fit":
    fit()
elif __name__ == "__main__" and sys.argv[1] == "collect":
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        for i, _ in enumerate(pool.map(collect, range(START, START + GAMES)), 1):
            if i % 28 == 0:
                print(i, "games", flush=True)
