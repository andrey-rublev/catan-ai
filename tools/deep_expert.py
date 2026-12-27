"""Does an even deeper trade search make Expert stronger? Rules: docs/deep_expert.md. Can be stopped and started again.

    .venv\\Scripts\\python.exe -u tools/deep_expert.py --workers 26
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from catan.engine import Game
from catan.rl import native
from catan.rl.offers import search_offers
from catan.rl.portable import PortableModel
from catan.rl.rollout import Leaves
from catan.rl.trading import TradeBot, room_moves

HARD, OUT = ROOT / "checkpoints/v11a-offers/hard.npz", ROOT / "runs/deep_expert"
SEED, BOARDS = 2_872_000_000_000, 1200
ARMS = dict(
    expert={},
    deep=dict(limit=200, kept=5, asked=40, tried=12, offer_worlds=32, confirm_worlds=64, reply_worlds=24),
)


@lru_cache(1)
def model() -> tuple:
    m = PortableModel(HARD)
    return m, Leaves(m.values)


def build(arm: str | None = None) -> TradeBot:
    """Today's Hard, or with ``arm`` the app's Expert with those settings."""
    m, leaves = model()
    bot = TradeBot(m.weights, m.search, trade_search=m.trade_search, trade_settings=m.trade_settings, values=m.values)
    if arm is not None:
        search_offers(bot)
        search, settings = bot.negotiator, dict(ARMS[arm])
        search.values = search.ask.values = leaves  # The same values as Expert's own, sooner.
        search.ask.worlds = settings.pop("reply_worlds", search.ask.worlds)
        for key, value in settings.items():
            if not hasattr(search, key):
                raise ValueError(key)
            setattr(search, key, value)
    return bot


def play(arm: str, seed: int, seat: int) -> tuple[int | None, float]:
    game, spent = Game.new(4, seed=seed, player_trades=True), 0.
    bots = [build(arm if p == seat else None) for p in range(4)]
    while not game.is_over:
        moves, p, start = room_moves(game), game.current_player, perf_counter()
        move = moves[0] if len(moves) == 1 else bots[p].act(game, moves)
        spent += (perf_counter() - start) * (p == seat)
        game.step(move)
    return game.winner, spent


def board(seed: int, path: Path, lock: str) -> None:
    rows = {arm: [play(arm, seed, seat) for seat in range(4)] for arm in ARMS}
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(dict(seed=seed, lock=lock, winners={k: [w for w, _ in v] for k, v in rows.items()},
                                    seconds={k: sum(s for _, s in v) for k, v in rows.items()})))
    part.replace(path)


def inputs() -> str:
    files = [HARD, native.LIBRARY, Path(__file__), *sorted(p for sub in ("engine", "bots", "rl") for kind in ("*.py", "*.json", "*.npz")
                                                          for p in (ROOT / "catan" / sub).rglob(kind))]
    digest = sha256()
    for path in files:
        digest.update(path.name.encode() + sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=26)
    parser.add_argument("--smoke", action="store_true", help="one game of each on another board")
    args = parser.parse_args()
    if native._LIB is None or not native.Net.fits(model()[0].values):
        raise SystemExit("Needs the compiled library and AVX2")
    if args.smoke:
        print({arm: play(arm, SEED + 900_000, 1) for arm in ARMS})
        return 0
    folder, lock = OUT / "boards", inputs()
    folder.mkdir(parents=True, exist_ok=True)
    paths = {seed: folder / f"{seed}.json" for seed in range(SEED, SEED + BOARDS)}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(board, seed, path, lock) for seed, path in paths.items() if not path.exists()]
        print(BOARDS - len(jobs), "boards were done already", flush=True)
        for n, job in enumerate(as_completed(jobs), BOARDS - len(jobs) + 1):
            job.result()
            if n % 50 == 0:
                print(n, "boards", flush=True)  # No wins before the end.
    rows = [json.loads(path.read_bytes()) for path in paths.values()]
    if inputs() != lock or any(row["lock"] != lock or row["seed"] != seed for seed, row in zip(paths, rows)):
        raise SystemExit("Something changed during the match")
    wins = np.array([[sum(w == seat for seat, w in enumerate(row["winners"][arm])) for arm in ARMS] for row in rows])
    ids = np.random.default_rng(SEED).integers(BOARDS, size=(10_000, BOARDS))
    lead = (wins[:, 1] - wins[:, 0]) / 4
    ci = np.percentile(lead[ids].mean(1), [2.5, 97.5]).tolist()
    result = dict(games=4 * BOARDS, wins=dict(zip(ARMS, wins.sum(0).tolist())), rates=dict(zip(ARMS, (wins.mean(0) / 4).tolist())),
                  lead=float(lead.mean()), ci95=ci, passed=ci[0] > 0,
                  seconds_a_game={arm: sum(row["seconds"][arm] for row in rows) / (4 * BOARDS) for arm in ARMS})
    (OUT / "match.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
