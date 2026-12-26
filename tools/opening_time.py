"""How long Hard's opening settlements take, and whether they changed.

Four copies of the Hard AI play the setup of fresh boards. Every settlement is timed and recorded.

    .venv\\Scripts\\python.exe tools/opening_time.py --boards 20               # the installed opening
    .venv\\Scripts\\python.exe tools/opening_time.py --boards 20 --careful     # docs/openings.json, judged by the value network
    .venv\\Scripts\\python.exe tools/opening_time.py --boards 5 --profile
    .venv\\Scripts\\python.exe tools/opening_time.py --boards 200 --workers 4 --picks a.json

Two ``--picks`` files from two versions of the code, or from runs with and without ``TIDEHOLD_NATIVE=0``, must be equal.
"""
import os

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import argparse
import cProfile
from dataclasses import asdict
from functools import lru_cache
import json
from multiprocessing import Pool
from pathlib import Path
import pstats
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from catan.engine import Game, Phase
from catan.rl import native
from catan.rl.portable import PortableBot
from catan.rl.search import JudgedOpeningSearch, SearchBot

SEED = 2_660_000_000_000


@lru_cache(None)
def planner(checkpoint: str, careful: bool) -> SearchBot:
    bot = PortableBot(Path(checkpoint)).trader.planner
    if careful:
        settings = json.loads((ROOT / "docs" / "openings.json").read_text())
        values, bot.weights = bot.weights, bot.main_policy or bot.weights
        bot.config = JudgedOpeningSearch(**(asdict(bot.config) | settings))
        bot.use_values(values)
    return bot


def setup(job: tuple[int, str, bool]) -> tuple[int, list[int], list[tuple[int, float]]]:
    """The settlements of one setup, and for each its number in the draft and its milliseconds."""
    seed, checkpoint, careful = job
    bot, game, picks, times = planner(checkpoint, careful), Game.new(4, seed=seed), [], []
    while game.state.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
        moves, settles = game.legal_actions(), game.state.phase == Phase.SETUP_SETTLEMENT
        start = time.perf_counter()
        move = bot.act(game, moves)
        if settles:
            times.append((game.state.setup_index, 1000 * (time.perf_counter() - start)))
        picks.append(move)
        game.step(move)
    return seed, picks, times


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--boards", type=int, default=20)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "v11a-turns" / "hard.npz"))
    parser.add_argument("--careful", action="store_true")
    parser.add_argument("--workers", type=int, default=1, help="more than one makes the times meaningless")
    parser.add_argument("--picks", type=Path)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    jobs = [(args.seed + i, args.checkpoint, args.careful) for i in range(args.boards)]
    setup(jobs[0])  # fills the caches
    profile = cProfile.Profile() if args.profile else None
    if args.workers > 1:
        with Pool(args.workers) as pool:
            done = pool.map(setup, jobs, chunksize=1)
    else:
        if profile:
            profile.enable()
        done = list(map(setup, jobs))
        if profile:
            profile.disable()
    if args.picks:
        args.picks.write_text(json.dumps([[seed, picks] for seed, picks, _ in done]))
    times = [t for *_, row in done for t in row]
    print("compiled" if native._LIB is not None else "Python", "careful" if args.careful else "installed", f"{len(times)} settlements")
    for name, numbers in (("first", range(4)), ("second", range(4, 8)), ("all", range(8))):
        ms = [t for i, t in times if i in numbers]
        print(f"{name:7} mean {np.mean(ms):7.1f}  p95 {np.percentile(ms, 95):7.1f}  most {max(ms):7.1f} ms")
    if profile:
        pstats.Stats(profile).sort_stats("tottime").print_stats(26)


if __name__ == "__main__":
    main()
