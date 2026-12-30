"""Is the next Hard fast enough on the laptop? At most 45 ms for 95 of 100 decisions, on one core of an idle laptop.

The PC packs everything the test needs into one folder, so nothing in the laptop's own copy of the project changes:

    .venv\\Scripts\\python.exe tools/laptop_timing.py --pack            on the PC, writes runs/laptop-timing
    python laptop_timing.py                                            in that folder on the laptop, about 5 minutes

Both versions play the same boards in turn against three HeuristicBots, as the release gate's timer does. The next Hard passes if its p95 is at most
45 ms for offers and for builds. Today's Hard, about 23 ms on an idle laptop, shows whether the laptop was idle enough.
"""
import os

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")  # before NumPy is loaded

import argparse
import json
from pathlib import Path
import platform
import shutil
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
PACKED = (HERE / "catan").exists()
ROOT = HERE if PACKED else HERE.parent
sys.path.insert(0, str(ROOT))

import numpy as np

import catan
from catan.bots import HeuristicBot
from catan.engine import Game, actions as A
from catan.rl import native
from catan.rl.portable import PortableBot
from catan.rl.trading import room_moves

MODELS = dict(today="checkpoints/v11a-offers", next="runs/settings-lesson")
START, LIMIT = 2_884_000_000_000, 45.


def pack(folder: Path) -> None:
    shutil.copytree(ROOT / "catan", folder / "catan", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"), dirs_exist_ok=True)
    for name, source in MODELS.items():
        (folder / name).mkdir(exist_ok=True)
        for file in ("hard.npz", "hard.json"):
            shutil.copy2(ROOT / source / file, folder / name / file)
    shutil.copy2(__file__, folder / Path(__file__).name)


def time_game(bot, seed: int, seat: int, calls: dict[str, list[float]]) -> None:
    game, medium = Game.new(4, seed=seed, player_trades=True), HeuristicBot()
    while not game.is_over:
        moves = room_moves(game)
        if game.current_player != seat:
            game.step(medium.act(game, moves))
            continue
        start = perf_counter()
        move = bot.act(game, moves)
        ms = 1000 * (perf_counter() - start)
        if len(moves) > 1:
            if max(moves) >= A.OFFER:
                calls["offers"].append(ms)
            if game.state.pending_offer is None:
                calls["builds"].append(ms)
        game.step(move)


def verdict(calls: dict[str, dict[str, list[float]]]) -> dict:
    p95 = {arm: {kind: round(float(np.percentile(ms, 95)), 1) for kind, ms in kinds.items()} for arm, kinds in calls.items()}
    return dict(p95=p95, decisions=len(calls["next"]["builds"]), passed=max(p95["next"].values()) <= LIMIT)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=int, default=30)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    if args.pack:
        folder = ROOT / "runs/laptop-timing"
        pack(folder)
        print("Packed", folder)
        return 0
    if Path(catan.__file__).resolve().parent != ROOT / "catan":
        raise SystemExit(f"Loaded the wrong copy of the game: {catan.__file__}")
    if native._LIB is None:
        raise SystemExit("The compiled library did not load, so the times would mean nothing. Please send this line to the chat on the PC.")
    bots = {arm: PortableBot(ROOT / (arm if PACKED else MODELS[arm]) / "hard.npz") for arm in MODELS}
    for bot in bots.values():  # loading the networks is not thinking
        time_game(bot, START - 1, 0, dict(offers=[], builds=[]))
    calls = {arm: dict(offers=[], builds=[]) for arm in bots}
    for i in range(args.games):
        for arm, bot in bots.items():
            time_game(bot, START + i, i % 4, calls[arm])
        print(f"game {i + 1} of {args.games}", flush=True)
    found = verdict(calls)
    print(f"\n{platform.node()}: {'FAST ENOUGH' if found['passed'] else 'TOO SLOW'} (limit {LIMIT:.0f} ms). Send these lines to the chat on the PC:")
    print(json.dumps(found))
    return 0


if __name__ == "__main__":
    sys.exit(main())
