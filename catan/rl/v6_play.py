"""Four-seat expert iteration data collection and single-worker throughput check."""
import argparse
import json
from concurrent.futures import Executor
from functools import lru_cache
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from catan.engine import Game
from .league import Player, export
from .search import SearchBot
from .v6_search import ALWAYS, choose


def outcomes(seats: np.ndarray, winner: int | None,
             points: list[int]) -> tuple[np.ndarray, np.ndarray]:
    margins = [(vp - max(points[:i] + points[i + 1:])) / 10 for i, vp in enumerate(points)]
    wins = seats == (-1 if winner is None else winner)
    return wins.astype(np.float32), np.asarray(margins, np.float32)[seats]


@lru_cache(maxsize=2)
def _bot(player: Player) -> SearchBot:
    bot = player.build()
    assert isinstance(bot, SearchBot)
    return bot


def collect(player: Player, seeds: range, fraction: float, temperature: float,
            *, always: bool = True) -> dict[str, np.ndarray]:
    bot = _bot(player)
    obs, masks, targets, searched = [], [], [], []
    outcomes_by_game, margins = [], []
    for seed in seeds:
        game = Game.new(seed=seed)
        rng = Random(f"v6-search:{seed}")
        seats = []
        while not game.is_over:
            moves = game.legal_actions()
            if len(moves) == 1:
                game.step(moves[0])
                continue
            use = (always and game.state.phase in ALWAYS) or rng.random() < fraction
            row = choose(bot, game, moves, use, temperature)
            obs.append(row.x)
            masks.append(row.mask)
            targets.append(row.target)
            searched.append(use)
            seats.append(game.current_player)
            game.step(row.action)
        scores = [game.state.victory_points(i) for i in range(4)]
        won, margin = outcomes(np.asarray(seats), game.winner, scores)
        outcomes_by_game.append(won)
        margins.append(margin)
    return dict(obs=np.asarray(obs, np.float16), mask=np.packbits(masks, axis=1),
                target=np.stack(targets), searched=np.asarray(searched),
                outcome=np.concatenate(outcomes_by_game), margin=np.concatenate(margins))


def _shard(path: Path, player: Player, seeds: range, fraction: float,
           temperature: float) -> tuple[int, int]:
    rows = collect(player, seeds, fraction, temperature)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **rows)
    tmp.replace(path)
    return len(rows["searched"]), int(rows["searched"].sum())


def generate(pool: Executor, folder: Path, player: Player, seed: int, games: int,
             fraction: float, temperature: float, workers: int) -> dict:
    start = perf_counter()
    folder.mkdir(exist_ok=True)
    size = max(1, min(8, games // workers))
    jobs = [pool.submit(_shard, folder / f"{i:06}.npz", player,
                        range(seed + i, seed + min(i + size, games)), fraction, temperature)
            for i in range(0, games, size)]
    counts, searched = zip(*(job.result() for job in jobs))
    seconds = perf_counter() - start
    return dict(games=games, decisions=sum(counts), searched=sum(searched),
                play_seconds=seconds, decisions_per_second=sum(counts) / seconds)


def benchmark() -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("checkpoints/v3a-search2/best.pt"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    with TemporaryDirectory() as folder:
        player = export(args.checkpoint, Path(folder) / "bench.npz")
        _bot(player)
        for name, fraction in (("off", 0.), ("mixed", .25), ("full", 1.)):
            start = perf_counter()
            count = searched = 0
            for i in range(args.games):
                seed = 610_000_000_000 + i
                data = collect(player, range(seed, seed + 1), fraction, .045, always=name != "off")
                count += len(data["searched"])
                searched += int(data["searched"].sum())
            seconds = perf_counter() - start
            print(json.dumps(dict(mode=name, games=args.games, decisions=count, searched=searched,
                                  seconds=seconds, decisions_per_second=count / seconds)), flush=True)


if __name__ == "__main__":
    benchmark()
