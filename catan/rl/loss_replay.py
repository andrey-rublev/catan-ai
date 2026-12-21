"""Record reproducible action logs for offline champion loss analysis."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

from catan.bots import HeuristicBot
from catan.engine import Game
from .combined_search import SCREEN_SEED
from .league import Player, export
from .rollout_finish import BASE, SOURCE
from .train import save_json, worker_pool

GAMES = 1200


def play(player: Player, start: int) -> list[dict]:
    champion, rival = player.build(), HeuristicBot()
    rows = []
    for index in range(start, start + 4):
        for seat in (None, index % 4):
            seed = SCREEN_SEED + (index if seat is None else index // 4)
            game = Game.new(seed=seed)
            actions = []
            while not game.is_over:
                moves = game.legal_actions()
                actor = champion if seat in (None, game.current_player) else rival
                action = moves[0] if len(moves) == 1 else actor.act(game, moves)
                actions.append(int(action))
                game.step(action)
            rows.append(dict(seed=seed, seat=seat, actions=actions, winner=game.winner))
    return rows


def record(output: Path, workers: int) -> None:
    output.mkdir(exist_ok=False)
    champion = export(SOURCE, output / "champion.npz")
    if champion.search != BASE:
        raise ValueError("Expected v3a-combined")
    save_json(dict(champion_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
                   games_per_field=GAMES, seed=SCREEN_SEED), output / "source.json")
    with worker_pool(workers) as pool, (output / "games.jsonl").open("x") as log:
        jobs = [pool.submit(play, champion, i) for i in range(0, GAMES, 4)]
        for i, job in enumerate(jobs, 1):
            for row in job.result():
                print(json.dumps(row), file=log)
            log.flush()
            if i % 10 == 0 or i == 1:
                print(i * 4, "games per field", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    record(args.output, args.workers)
