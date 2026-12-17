"""Seat-balanced raw and search evaluation with Wilson binomial intervals."""
import argparse
from concurrent.futures import Executor
from math import log10, sqrt
from pathlib import Path

from catan.engine import Game
from .encode import TO_ENGINE, decision
from .opponents import HEURISTIC, RANDOM, Uniform, baseline
from .rollout import Weights, predict
from .search import SearchBot, SearchConfig

HELD_OUT = 3_000_000_000


def elo_delta(rate: float, baseline: float) -> float | None:
    """Difference in win log-odds against the same field, on a 400-point scale."""
    if not (0 < rate < 1 and 0 < baseline < 1):
        return None
    return 400 * log10(rate * (1 - baseline) / (baseline * (1 - rate)))


def wilson(wins: int, n: int) -> tuple[float, float]:
    z = 1.95996398454
    p = wins / n
    center = p + z * z / (2 * n)
    radius = z * sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    scale = 1 + z * z / n
    return max(0., (center - radius) / scale), min(1., (center + radius) / scale)


def _matches(weights: Weights, kind: type, seed: int, indices: range,
             search: SearchConfig | None = None) -> int:
    planner = SearchBot(weights, search) if search else None
    wins = 0
    for index in indices:
        seat = index % 4
        game = Game.new(4, seed=seed + index)
        bots = {p: baseline(kind, seed + index * 4 + p) for p in range(4) if p != seat}
        while not game.is_over:
            p = game.current_player
            moves = game.legal_actions()
            if len(moves) == 1:
                action = moves[0]
            elif p == seat and planner:
                action = planner.act(game, moves)
            elif p == seat:
                x, mask = decision(game)
                logits, _ = predict(weights, x[None], mask[None])
                action = int(TO_ENGINE[p, logits.argmax()])
            else:
                action = bots[p].act(game, moves)
            game.step(action)
        wins += int(game.winner == seat)
    return wins


def evaluate(weights: Weights, games: int, seed: int, pool: Executor | None = None,
             workers: int = 1, *, search: SearchConfig | None = None,
             heuristic_only: bool = False) -> dict[str, float | int | str]:
    if games <= 0 or games % 4:
        raise ValueError("Evaluation games must be a positive multiple of four")
    results: dict[str, float | int | str] = {}
    for label, kind in (("random", RANDOM), ("heuristic", HEURISTIC)):
        if heuristic_only and label == "random":
            continue
        if kind is None:
            print("heuristic unavailable (skipped)", flush=True)
            results[label + "_games"] = 0
            continue
        if pool is None:
            wins = _matches(weights, kind, seed, range(games), search)
        else:
            count = min(games, workers)
            tasks = [pool.submit(_matches, weights, kind, seed, range(i, games, count), search)
                     for i in range(count)]
            wins = sum(t.result() for t in tasks)
        low, high = wilson(wins, games)
        name = "uniform fallback" if kind is Uniform else kind.__name__
        print(f"vs 3x {name} {wins}/{games} ({wins/games:.1%}), 95% CI [{low:.1%}, {high:.1%}]",
              flush=True)
        results.update({label + "_games": games, label + "_rate": wins / games,
                        label + "_low": low, label + "_high": high, label + "_bot": name})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--games", type=int, default=200, help="per opponent, multiple of four")
    parser.add_argument("--seed", type=int, default=HELD_OUT)
    parser.add_argument("--search", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--heuristic-only", action="store_true")
    parser.add_argument("--compare", action="store_true", help="paired seeds, raw then search")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    from .model import load_model
    from .train import worker_pool

    with worker_pool(args.workers) as pool:
        model = load_model(args.checkpoint)
        weights = model.cpu_weights()
        search = model.search
        if args.compare or args.search:
            search = search or SearchConfig()
        elif args.search is False:
            search = None
        print(f"seed={args.seed} search={search}", flush=True)
        if args.compare:
            raw = evaluate(weights, args.games, args.seed, pool, args.workers,
                           heuristic_only=args.heuristic_only)
        result = evaluate(weights, args.games, args.seed, pool, args.workers, search=search,
                          heuristic_only=args.heuristic_only)
        if args.compare:
            print("Heuristic field Elo delta", elo_delta(result["heuristic_rate"], raw["heuristic_rate"]))


if __name__ == "__main__":
    main()
