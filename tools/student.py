"""A small copy of Hard's value network, so that Hard can afford the wide trade search that makes Expert stronger.

About 70% of the time of ``OfferSearch`` goes to the value network, 47 microseconds a position on the laptop. The student learns its answers on
exactly the positions that search asks about: ends of our turns, and ends of rollouts seen by us and by the rivals we would trade with.

    .venv\\Scripts\\python.exe tools/student.py collect   # searches at some decisions of games between four v11a-offers; resumes
    .venv\\Scripts\\python.exe tools/student.py pack      # one file for training
    .venv\\Scripts\\python.exe tools/student.py fit       # writes runs/student/student.npz
"""
import argparse
import json
import os
from pathlib import Path
from random import Random
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(key, "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

import value_refit as refit
from catan.engine import Game, Phase, actions as A
from catan.rl.offers import search_offers
from catan.rl.rollout import _sites, predict_values
from catan.rl.trading import room_moves
from tools.next69 import hard

OUT = ROOT / "runs" / "student"
GAMES = OUT / "games"
SEEDS = 2_870_000_000_000
HELD_OUT = 10  # every tenth game tests the student
SEARCHED = .12  # share of a game's proposing decisions that are searched widely
ROWS = 2000  # most positions kept from one game
_BOTS: list = []


def _bots() -> tuple[list, object, list]:
    """Four Hard AIs, the wide searcher, and what its value network was asked."""
    if not _BOTS:
        wide, asked = hard(), []
        search_offers(wide)
        weights = wide.planner.weights

        def values(kind: int):
            def ask(leaves: np.ndarray) -> np.ndarray:
                out = predict_values(weights, leaves, skip_zeros=True)
                asked.append((kind, leaves.astype(np.float16), out.astype(np.float32)))
                return out
            return ask

        wide.negotiator.values, wide.negotiator.ask.values, wide.planner.leaves = values(0), values(1), values(2)
        _BOTS.extend(([hard() for _ in range(4)], wide, asked))
    return tuple(_BOTS)


def collect(seed: int) -> dict:
    table, wide, asked = _bots()
    asked.clear()
    rng, game, searches, searched = Random(f"student:{seed}"), Game.new(4, seed=seed, player_trades=True), [], 0
    while not game.is_over:
        moves, p, s = room_moves(game), game.current_player, game.state
        if len(moves) > 1:
            if s.phase == Phase.MAIN and s.pending_offer is None and moves[-1] >= A.OFFER and rng.random() < SEARCHED:
                before = len(asked)
                wide.act(game, moves)
                searches += [searched] * (len(asked) - before)
                searched += 1
            move = table[p].act(game, moves)
        else:
            move = moves[0]
        game.step(move)
    # Whole batches, because the student has to order the positions of one batch.
    order, kept, rows = list(range(len(asked))), [], 0
    rng.shuffle(order)
    for i in order:
        if len(asked[i][2]) > 1:
            kept.append(i)
            rows += len(asked[i][2])
            if rows >= ROWS:
                break
    if kept:
        kept.sort()
        np.savez_compressed(GAMES / f"{seed}.npz", x=np.concatenate([asked[i][1] for i in kept]), y=np.concatenate([asked[i][2] for i in kept]),
                            batches=np.array([(searches[i], asked[i][0], len(asked[i][2])) for i in kept]))
    asked.clear()
    return dict(seed=seed, rows=rows, searched=searched)


def pack() -> None:
    files = sorted(GAMES.glob("*.npz"), key=lambda f: int(f.stem))
    sizes = [json.loads(line)["rows"] for line in (OUT / "games.jsonl").read_text().splitlines()]
    x = np.lib.format.open_memmap(OUT / "x.npy", "w+", np.float16, (sum(sizes), 1684))
    ys, batches, at = [], [], 0
    for n, file in enumerate(files):
        with np.load(file) as data:
            y = data["y"]
            x[at:at + len(y)] = data["x"]
            for search, kind, size in data["batches"].tolist():
                batches.append((at, size, kind, search, n))
                at += size
            ys.append(y)
    if at != sum(sizes):
        raise RuntimeError(f"{at} positions in the files, {sum(sizes)} in the log")
    x.flush()
    np.savez(OUT / "y.npz", y=np.concatenate(ys), batches=np.array(batches))
    print(len(files), "games,", at, "positions,", len(batches), "batches")


def income(x: np.ndarray) -> np.ndarray:
    """What the big network is told about each player's production, one row per position."""
    sites = _sites(x)
    return ((sites[:, :, :4] + 2 * sites[:, :, 4:8]).transpose(0, 2, 1) @ sites[:, :, 16:]).reshape(len(x), -1)


def report(got: np.ndarray, want: np.ndarray, batches: np.ndarray) -> dict:
    """Errors in win chance, and what is lost by taking the student's best of a batch instead of the network's."""
    out = {}
    for kind, name in enumerate(("offers", "replies", "turns")):
        spread, wrong, lost, same, points = [], [], [], [], []
        for at, size, k, *_ in batches:
            if k == kind:
                g, w = got[at:at + size], want[at:at + size]
                points.append(np.abs(g - w).mean())
                spread.append(((w - w.mean()) ** 2).mean())
                wrong.append((((g - g.mean()) - (w - w.mean())) ** 2).mean())
                lost.append(w.max() - w[g.argmax()])
                same.append(g.argmax() == w.argmax())
        if points:
            out[name] = dict(batches=len(points), error=float(np.mean(points)), unexplained=float(np.mean(wrong) / np.mean(spread)),
                             lost=float(np.mean(lost)), same_best=float(np.mean(same)))
    return out


def fit(width: int, second: int, epochs: int, threads: int, name: str) -> dict:
    import torch
    torch.manual_seed(0), torch.set_num_threads(threads)
    x = np.load(OUT / "x.npy", mmap_mode="r")
    with np.load(OUT / "y.npz") as data:
        y, batches = data["y"], data["batches"]
    test = batches[:, 4] % HELD_OUT == HELD_OUT - 1
    train, held = batches[~test], batches[test]
    layers = [torch.nn.Linear(1684 + 20, width), torch.nn.ReLU(), torch.nn.Linear(width, second), torch.nn.ReLU(), torch.nn.Linear(second, 1)]
    net = torch.nn.Sequential(*layers)
    group = 48
    steps = epochs * (len(train) // group)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    rng = np.random.default_rng(0)

    def inputs(some: np.ndarray) -> torch.Tensor:
        rows = np.concatenate([np.arange(at, at + size) for at, size in some[:, :2]])
        part = np.asarray(x[rows], dtype=np.float32)
        return torch.from_numpy(np.concatenate((part, income(part)), 1)), rows

    def judge() -> dict:
        got = np.zeros(len(y), np.float32)
        with torch.no_grad():
            for i in range(0, len(held), 200):
                part, rows = inputs(held[i:i + 200])
                got[rows] = torch.sigmoid(net(part)[:, 0]).numpy()
        return report(got, y, held)

    for epoch in range(epochs):
        order, total = rng.permutation(len(train)), 0.
        for b in range(0, len(order) - group + 1, group):
            some = train[np.sort(order[b:b + group])]
            part, rows = inputs(some)
            sizes = torch.from_numpy(some[:, 1])
            owner = torch.repeat_interleave(torch.arange(group), sizes)
            off = torch.sigmoid(net(part)[:, 0]) - torch.from_numpy(y[rows])
            mean = torch.zeros(group).index_add_(0, owner, off) / sizes
            # The order within a batch decides moves, the level only matters against finished games.
            loss = 100 * (((off - mean[owner]) ** 2).mean() + .1 * (off ** 2).mean())
            opt.zero_grad(), loss.backward(), opt.step(), plan.step()
            total += float(loss.detach())
        print(epoch, round(total / (len(order) // group), 4), json.dumps(judge()) if epoch % 2 or epoch == epochs - 1 else "", flush=True)
    w = net.state_dict()
    np.savez(OUT / f"{name}.npz", **{f"{part}{i}": w[f"{2 * i}.{long}"].numpy() for i in range(3) for part, long in (("w", "weight"), ("b", "bias"))})
    result = dict(width=width, second=second, train=int(train[:, 1].sum()), held_out=int(held[:, 1].sum()), games=int(batches[:, 4].max() + 1), **judge())
    (OUT / f"{name}.json").write_text(json.dumps(result, indent=1))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("collect", "pack", "fit"))
    parser.add_argument("--games", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--second", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--name", default="student")
    args = parser.parse_args()
    GAMES.mkdir(parents=True, exist_ok=True)
    if args.step == "collect":
        rows = refit.spread(range(SEEDS, SEEDS + args.games), args.workers, OUT / "games.jsonl", collect)
        print(len(rows), "games,", sum(r["rows"] for r in rows), "positions")
    elif args.step == "pack":
        pack()
    else:
        print(json.dumps(fit(args.width, args.second, args.epochs, args.workers, args.name), indent=1))


if __name__ == "__main__":
    main()
