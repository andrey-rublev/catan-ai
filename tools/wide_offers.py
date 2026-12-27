"""Hard with a wider offer search against three of today's Hard. Rules: docs/wide_offers.md.

    .venv\\Scripts\\python.exe tools/wide_offers.py time     the release gate's timer, on an idle computer
    .venv\\Scripts\\python.exe tools/wide_offers.py match    600 boards x 4 seats, can be stopped and started again
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from catan.engine import Game
from catan.rl import native, release_gate as gate
from catan.rl.trading import room_moves

SOURCE, OUT = ROOT / "checkpoints/v11a-offers/best.pt", ROOT / "runs/wide_offers"
MATCH, TIMING, BOARDS, NEEDED = 2_871_000_000_000, 2_870_000_800_000, 600, 636


def save_json(path: Path, value: dict) -> None:
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(value, indent=1), encoding="utf-8")
    part.replace(path)


def inputs() -> dict:
    return gate._inputs(SOURCE, SOURCE, None, offers3=True)


def prepare():
    return gate._prepare(SOURCE, OUT / "candidate.pt", offers3=True), gate._prepare(SOURCE, OUT / "hard.pt")


def time() -> None:
    result = gate._timing(prepare()[0], None, TIMING, 20)
    result["passed"] = all(result[k]["p95"] <= 45 for k in ("trade", "build"))
    save_json(OUT / "time.json", result | dict(hashes=inputs()))
    print(json.dumps(result))


def board(players, seed: int, path: Path, lock: str) -> None:
    """Every seat has its own bot, because a shared one would forget what it learned about its rivals."""
    winners = []
    for seat in range(4):
        game = Game.new(4, seed=seed, player_trades=True)
        bots = [gate._CachedTrader(players[p != seat]) for p in range(4)]
        while not game.is_over:
            moves = room_moves(game)
            game.step(moves[0] if len(moves) == 1 else bots[game.current_player].act(game, moves))
        winners.append(game.winner)
    save_json(path, dict(seed=seed, lock=lock, winners=winners))


def match(workers: int = 6) -> None:
    timed = json.loads((OUT / "time.json").read_bytes())
    if not timed["passed"] or timed["hashes"] != inputs():
        raise SystemExit("This exact candidate has not passed the timer")
    lock = sha256(json.dumps(timed["hashes"], sort_keys=True).encode()).hexdigest()
    folder = OUT / "match"
    folder.mkdir(exist_ok=True)
    paths = {seed: folder / f"{seed}.json" for seed in range(MATCH, MATCH + BOARDS)}
    players = prepare()
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(board, players, seed, path, lock) for seed, path in paths.items() if not path.exists()]
        for n, job in enumerate(as_completed(jobs), BOARDS - len(jobs) + 1):
            job.result()
            if n % 25 == 0:
                print(n, "boards", flush=True)  # No wins before the end.
    if inputs() != timed["hashes"]:
        raise SystemExit("The candidate changed during the match")
    rows = [json.loads(path.read_bytes()) for path in paths.values()]
    if any(row["lock"] != lock or row["seed"] != seed or len(row["winners"]) != 4 for seed, row in zip(paths, rows)):
        raise SystemExit("A board does not belong to this match")
    wins = sum(winner == seat for row in rows for seat, winner in enumerate(row["winners"]))
    result = dict(wins=wins, games=4 * BOARDS, rate=wins / (4 * BOARDS), needed=NEEDED, passed=wins >= NEEDED)
    save_json(OUT / "match.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    if native._LIB is None:
        raise SystemExit("Run python -m catan.rl.native first")
    OUT.mkdir(parents=True, exist_ok=True)
    dict(time=time, match=match)[sys.argv[1]]()
