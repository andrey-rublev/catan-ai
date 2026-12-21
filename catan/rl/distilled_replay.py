"""Compare draft and distilled rival forecasts on Task 28's replay boards."""
import argparse
from collections import Counter
from pathlib import Path

from catan.engine import Game, Phase
from .distilled_rival import DistilledBot
from .league import Player, export
from .rival_opening import REPLAY_SEED, predicted_return
from .rollout_finish import BASE, SOURCE
from .search import SearchBot, SearchConfig
from .train import save_json, worker_pool


def replay(player: Player, seed: int) -> list[dict]:
    champion = player.build()
    planner = SearchBot(champion.weights, SearchConfig(draft=True))
    rivals = {"draft": planner, "distilled": DistilledBot(champion.weights, planner.config)}
    game = Game.new(seed=seed)
    rows = []
    while game.state.turn == 0:
        moves = game.legal_actions()
        action = champion.act(game, moves)
        seat = game.current_player
        if game.state.phase == Phase.SETUP_SETTLEMENT and seat < 3:
            if game.state.setup_index < 4:
                guesses = {name: predicted_return(game, action, planner, rival)
                           for name, rival in rivals.items()}
                rows.append(dict(seed=seed, seat=seat, first=action, guesses=guesses))
            else:
                row = rows[seat]
                row["actual"] = action
                row["legal"] = [name for name, guess in row["guesses"].items() if guess in moves]
        game.step(action)
    return rows


def diagnose(output: Path, workers: int) -> None:
    output.mkdir(exist_ok=False)
    player = export(SOURCE, output / "champion.npz")
    if player.search != BASE:
        raise ValueError("Expected v3a-combined")
    with worker_pool(workers) as pool:
        tasks = [pool.submit(replay, player, REPLAY_SEED + i) for i in range(40)]
        rows = [row for task in tasks for row in task.result()]
    results = dict(seed=REPLAY_SEED, positions=len(rows),
                   legal=Counter(name for row in rows for name in row["legal"]),
                   exact=Counter(name for row in rows for name, guess in row["guesses"].items()
                                 if guess == row["actual"]))
    print(results)
    save_json(dict(rows=rows), output / "rows.json")
    save_json(results, output / "replay.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    diagnose(args.output, args.workers)
