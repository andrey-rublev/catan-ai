"""Four-seat matched evaluation. Workers load NumPy weights once per field."""
import argparse
import json
from concurrent.futures import Executor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from catan.bots import HeuristicBot
from catan.engine import Game
from .encode import TO_ENGINE, decision
from .evaluate import wilson
from .rollout import predict
from .search import SearchBot, SearchConfig
from .train import worker_pool


@dataclass(frozen=True)
class Player:
    weights: Path | None = None
    search: SearchConfig | None = None

    def build(self) -> HeuristicBot | SearchBot:
        if self.weights is None:
            return HeuristicBot()
        with np.load(self.weights) as data:
            return SearchBot(dict(data), self.search) if self.search else Greedy(dict(data))


class Greedy(SearchBot):
    def act(self, game: Game, legal_actions: list[int]) -> int:
        x, mask = decision(game)
        logits, _ = predict(self.weights, x[None], mask[None])
        return int(TO_ENGINE[game.current_player, logits.argmax()])


def export(checkpoint: Path, destination: Path, search: SearchConfig | None = None) -> Player:
    from .model import load_model

    model = load_model(checkpoint)
    with destination.with_suffix(".tmp").open("wb") as stream:
        np.savez(stream, **model.cpu_weights())
    destination.with_suffix(".tmp").replace(destination)
    return Player(destination, search or model.search)


def _matches(field: list[Player], seed: int, indices: range) -> list[int]:
    bots = {player: player.build() for player in dict.fromkeys(field)}
    seats = [bots[player] for player in field]
    wins = [0] * 4
    for index in indices:
        game = Game.new(seed=seed + index // 4)
        while not game.is_over:
            moves = game.legal_actions()
            bot = seats[(game.current_player - index) % 4]
            game.step(moves[0] if len(moves) == 1 else bot.act(game, moves))
        if game.winner is not None:
            wins[(game.winner - index) % 4] += 1
    return wins


def match(pool: Executor, workers: int, players: dict[str, Player], field: list[str],
          games: int, seed: int) -> dict:
    """Report each policy's per-seat win probability and total field share."""
    if games < 4 or games % 4 or len(field) != 4:
        raise ValueError("Expected four entries and complete seat rotations")
    start = perf_counter()
    count = min(games, workers)
    entries = [players[k] for k in field]
    tasks = [pool.submit(_matches, entries, seed, range(i, games, count)) for i in range(count)]
    totals = [sum(col) for col in zip(*(t.result() for t in tasks))]
    table = {}
    for name in dict.fromkeys(field):
        wins = sum(n for k, n in zip(field, totals) if k == name)
        seats = games * field.count(name)
        low, high = wilson(wins, seats)
        table[name] = dict(wins=wins, seats=seats, rate=wins / seats,
                           low=low, high=high, share=wins / games)
    result = dict(field=field, seed=seed, games=games, draws=games - sum(totals),
                  table=table, seconds=perf_counter() - start)
    print(json.dumps(result), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--field", default="candidate,v3a,v3a,v3a")
    parser.add_argument("--tree", action="store_true", help="override candidate with v4 serving preset")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed", type=int, default=4_200_000_000)
    args = parser.parse_args()
    search = None
    if args.tree:
        import yaml
        search = SearchConfig(**yaml.safe_load(Path("configs/v4.yaml").read_text())["serving"])
    with TemporaryDirectory() as folder, worker_pool(args.workers) as pool:
        dest = Path(folder)
        players = {"candidate": export(args.checkpoint, dest / "candidate.npz", search),
                   "heuristic": Player()}
        field = args.field.split(",")
        for name in ("v2a", "v3a"):
            if name in field:
                players[name] = export(Path("checkpoints") / name / "best.pt", dest / f"{name}.npz")
        match(pool, args.workers, players, field, args.games, args.seed)


if __name__ == "__main__":
    main()
