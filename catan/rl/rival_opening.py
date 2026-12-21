"""Measure return-site availability in champion setup replays."""
import argparse
from collections import Counter
from pathlib import Path

from catan.bots import HeuristicBot
from catan.engine import Game, Phase
from catan.engine.actions import SETTLEMENT
from .forecast import _ReplyBot
from .league import Player, export
from .rollout_finish import BASE, SOURCE
from .search import SearchBot, SearchConfig
from .train import save_json, worker_pool

REPLAY_SEED = 8_922_000_000
TABLES = ("draft", "heuristic", "rivals_only", "return_only", "reduced")


def predicted_return(game: Game, first: int, planner: SearchBot,
                     rival: SearchBot | HeuristicBot) -> int:
    """Play the specified forecast table up to our second settlement."""
    draft = game.clone()
    p = game.current_player
    draft.step(first)
    while draft.current_player != p or draft.state.phase != Phase.SETUP_SETTLEMENT:
        actor = planner if draft.current_player == p else rival
        draft.step(actor.act(draft, draft.legal_actions()))
    return planner.act(draft, draft.legal_actions())


def replay(player: Player, seed: int) -> list[dict]:
    champion = player.build()
    planner = SearchBot(champion.weights, SearchConfig(draft=True))
    reduced = _ReplyBot(champion.weights, SearchConfig(seed=BASE.seed, draft=True,
                                                       balanced_opening=True))
    game = Game.new(seed=seed)
    rows = []
    while game.state.turn == 0:
        moves = game.legal_actions()
        move = champion.act(game, moves)
        if game.state.phase == Phase.SETUP_SETTLEMENT:
            seat = game.current_player
            if game.state.setup_index < 4:
                rows.append(dict(seed=seed, seat=seat, first=move,
                                 draft=predicted_return(game, move, planner, planner),
                                 heuristic=predicted_return(game, move, planner, champion.fast),
                                 rivals_only=predicted_return(game, move, planner, reduced),
                                 return_only=predicted_return(game, move, reduced, planner),
                                 reduced=predicted_return(game, move, reduced, reduced)))
            else:
                row = rows[seat]
                row["actual"] = move
                for name in TABLES:
                    site = row[name]
                    row[name + "_status"] = (
                        "free" if site in moves else
                        "taken" if game.state.owners[site - SETTLEMENT] >= 0 else "blocked")
        game.step(move)
    return rows


def diagnose(output: Path, workers: int) -> None:
    output.mkdir(exist_ok=False)
    player = export(SOURCE, output / "champion.npz")
    if player.search != BASE:
        raise ValueError("Expected v3a-combined")
    with worker_pool(workers) as pool:
        tasks = [pool.submit(replay, player, REPLAY_SEED + i) for i in range(40)]
        rows = [row for task in tasks for row in task.result()]
    for seat in range(4):
        for name in TABLES:
            group = [row for row in rows if row["seat"] == seat]
            counts = Counter(row[name + "_status"] for row in group)
            print(seat, name, counts, "exact", sum(row[name] == row["actual"] for row in group))
    save_json(dict(rows=rows), output / "replay.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    diagnose(args.output, args.workers)
