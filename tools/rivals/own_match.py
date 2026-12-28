"""Two of our AIs against two of our own simpler strategy bots, in our engine with player trades on.

    python tools/rivals/own_match.py --bot city --boards 100 --workers 8 --out runs/own
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "rivals")]

from catan.bots import STYLES, HeuristicBot
from catan.engine import Game
from catan.rl.trading import room_moves
from common import brain, seatings, wilson

BOTS = {"medium": HeuristicBot, **{name: STYLES[name] for name in ("city", "road", "army", "port", "raider")}}


def play(seed: int, level: str, bot: str) -> dict:
    """One board, once for each way to seat the two pairs."""
    start, wins, points = perf_counter(), [], []
    for seats in seatings(2):
        table = [brain(level, True, seats.index(i)) if i in seats else BOTS[bot](trades=True) for i in range(4)]
        game = Game.new(4, seed=seed, player_trades=True)
        while not game.is_over:
            moves = room_moves(game)
            game.step(moves[0] if len(moves) == 1 else table[game.current_player].act(game, moves))
        wins.append(game.winner in seats)
        points.append([game.state.victory_points(i) for i in range(4)])
    return dict(seed=seed, wins=wins, points=points, seconds=perf_counter() - start)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bot", choices=BOTS, required=True)
    parser.add_argument("--level", choices=("expert", "hard", "medium"), default="expert")
    parser.add_argument("--boards", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2_880_000_000_000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"2v2-{args.level}-vs-{args.bot}.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    seen = {r["seed"] for r in rows}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(play, s, args.level, args.bot) for s in range(args.seed, args.seed + args.boards) if s not in seen]
        for job in as_completed(jobs):
            rows.append(job.result())
            with path.open("a") as file:
                file.write(json.dumps(rows[-1]) + "\n")
    wins, games = sum(sum(r["wins"]) for r in rows), 6 * len(rows)
    print(json.dumps(dict(level=args.level, bot=args.bot, wins=wins, games=games, rate=wins / games, wilson=wilson(wins, games),
                          seats=[sum(r["wins"][i] for r in rows) for i in range(6)],
                          seconds_per_game=sum(r["seconds"] for r in rows) / games)), flush=True)


if __name__ == "__main__":
    main()
