"""A small network that ranks where turns end, so that the offer search asks the full value network far less often.

``OfferSearch.gains`` values up to 60 turns for each of about 20 hands to find the exchanges that help most. This student
learns the full network's log odds on exactly those positions, relative to the others of the same search. It only decides
which few positions the full network sees.

    .venv\\Scripts\\python.exe tools/offer_rank.py collect    # positions from the match bot's own games; resumes
    .venv\\Scripts\\python.exe tools/offer_rank.py fit        # writes catan/rl/offer_rank.npz
"""
import argparse
import json
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

import offers
import value_refit as refit
from catan.rl import native
from catan.rl.offers import RANKER, OfferSearch, settled
from catan.rl.rollout import predict_values
from catan.rl.trade_search_value import terms
from catan.rl.turn_plans import MAX_ACTIONS

OUT = ROOT / "runs" / "offer_rank"
SEEDS = 2_725_000_000_000
KEPT = .35  # share of searches saved


def hands(view, moves: list[int]) -> list:
    """The distinct hands an offer could lead to, and today's, as ``OfferSearch.gains`` meets them."""
    out = {None: settled(view)}
    holder = max((q for q in range(view.num_players) if q != view.player), key=view.resource_counts.__getitem__)
    for i in (i for i in moves if i >= offers.A.OFFER and i not in view.offers):
        _, _, t, m = terms(i)
        if 19 - view.bank[t] - view.resources[t] >= m and view.resource_counts[holder] >= m:
            after = settled(view, i, holder)
            out.setdefault(after.resources, after)
    return list(out.values())


def collect(seed: int) -> dict:
    bot, rng, x, y, groups = offers.trader("guesses"), Random(f"rank:{seed}"), [], [], []
    weights, original = bot.planner.weights, OfferSearch.propose

    def propose(self, view, moves, fallback):
        if self is bot.negotiator and rng.random() < KEPT:
            for h, after in enumerate(hands(view, moves)):
                leaves = native.turns(after, self.limit, MAX_ACTIONS)[1]
                q = np.clip(predict_values(weights, leaves, skip_zeros=True), 1e-6, 1 - 1e-6)
                x.append(leaves.astype(np.float16))
                y.append(np.log(q / (1 - q)))
                groups.append((view.turn, h, len(q)))
        return original(self, view, moves, fallback)

    OfferSearch.propose = propose
    try:
        bot.cache.clear(), offers.hard().cache.clear()
        offers.play(seed, seed % 4, bot)
    finally:
        OfferSearch.propose = original
    if x:
        np.savez_compressed(OUT / "games" / f"{seed}.npz", x=np.concatenate(x), y=np.concatenate(y).astype(np.float32), groups=np.array(groups))
    return dict(seed=seed, rows=sum(map(len, y)), saved=bool(x))


def load(seeds: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Positions, log odds, and the search and hand each belongs to."""
    xs, ys, searches, held, n = [], [], [], [], 0
    for seed in seeds:
        with np.load(OUT / "games" / f"{seed}.npz") as data:
            xs.append(data["x"])
            ys.append(data["y"])
            for turn, h, size in data["groups"]:
                n += h == 0
                searches += [n] * size
                held += [h] * size
    return np.concatenate(xs), np.concatenate(ys), np.array(searches), np.array(held)


def recall(score: np.ndarray, y: np.ndarray, search: np.ndarray, held: np.ndarray, budgets=(20, 40, 80, 120)) -> dict:
    """Of the ten exchanges with the best turn, how many keep that turn among the ``budget`` best scores of the search."""
    out = {b: [] for b in budgets}
    for s in np.unique(search):
        rows = np.flatnonzero(search == s)
        order = rows[np.argsort(-score[rows])]
        tops = {h: r[y[r].argmax()] for h in np.unique(held[rows]) if h for r in [rows[held[rows] == h]]}
        best = sorted(tops.values(), key=lambda i: -y[i])[:10]
        for b in budgets:
            chosen = set(order[:b])
            out[b].append(np.mean([i in chosen for i in best]) if best else 1.)
    return {b: round(float(np.mean(v)), 3) for b, v in out.items()}


def fit(width: int, epochs: int) -> dict:
    import torch
    rows = [json.loads(line) for line in (OUT / "games.jsonl").read_text().splitlines()]
    seeds = sorted(r["seed"] for r in rows if r["saved"])
    split = len(seeds) * 5 // 6
    (x, y, s, _), (tx, ty, ts, th) = load(seeds[:split]), load(seeds[split:])
    torch.manual_seed(0), torch.set_num_threads(6)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], width), torch.nn.ReLU(), torch.nn.Linear(width, 1))
    starts = np.flatnonzero(np.diff(s, prepend=-1))
    ends = np.append(starts[1:], len(s))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    steps = epochs * (len(starts) // 8)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)
    rng, test = np.random.default_rng(0), torch.from_numpy(tx.astype(np.float32))
    for epoch in range(epochs):
        order = rng.permutation(len(starts))
        for b in range(0, len(order) - 7, 8):
            loss = 0.
            for g in order[b:b + 8]:
                rows_ = np.arange(starts[g], ends[g])
                if len(rows_) > 512:
                    rows_ = rng.choice(rows_, 512, replace=False)
                want = torch.from_numpy(y[rows_])
                got = net(torch.from_numpy(x[rows_].astype(np.float32)))[:, 0]
                loss = loss + (((got - got.mean()) - (want - want.mean())) ** 2).mean() / 8
            opt.zero_grad(), loss.backward(), opt.step(), plan.step()
        with torch.no_grad():
            score = net(test)[:, 0].numpy()
        print(epoch, round(float(loss.detach()), 5), recall(score, ty, ts, th), flush=True)
    w = net.state_dict()
    np.savez(RANKER, first=w["0.weight"].numpy(), bias=w["0.bias"].numpy(), last=w["2.weight"].numpy()[0])
    return dict(games=[split, len(seeds) - split], positions=[len(y), len(ty)], width=width, recall=recall(score, ty, ts, th),
                perfect=recall(ty, ty, ts, th))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("collect", "fit"))
    parser.add_argument("--games", type=int, default=120)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    (OUT / "games").mkdir(parents=True, exist_ok=True)
    if args.step == "collect":
        rows = refit.spread(range(SEEDS, SEEDS + args.games), args.workers, OUT / "games.jsonl", collect)
        print(len(rows), "games,", sum(r["rows"] for r in rows), "positions")
    else:
        result = fit(args.width, args.epochs)
        (OUT / "fit.json").write_text(json.dumps(result, indent=1))
        print(json.dumps(result))


if __name__ == "__main__":
    main()
