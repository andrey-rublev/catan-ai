"""How many playouts must a value network see to learn its own mistakes?

rl_v11 would learn from games between Hard AIs, which cost far more than HeuristicBot playouts. This uses the playouts
already saved by tools/value_refit.py and tools/value_gaps.py to see what a smaller number can teach. Fixed before the
first fit:
  * Each position keeps K of its 24 playouts, drawn at random, and their average is the whole target. With K = 1 this is
    one finished game per position, the cheapest label there is.
  * Everything else is the plain fit of value_gaps.py with a random symmetry per position and pass, 3 passes.
  * Score: the share of the network's true error explained on the 150 games value_gaps.py used to choose its fit, for
    single positions and for the differences between turns. Best pass by differences, so slightly flattering to all.
  * No game is played, so this says what can be learned, not what wins.

    .venv\\Scripts\\python.exe tools/value_need.py
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

import value_gaps as gaps
import value_refit as refit

OUT = ROOT / "runs" / "value_need"
FITS = {"1/4 of positions x 1": (4, 1), "all x 1": (1, 1), "all x 4": (1, 4), "all x 24": (1, 24)}


def thin(wins: np.ndarray, keep: int, rng: np.random.Generator) -> np.ndarray:
    """Win rate over ``keep`` of the playouts, drawn without replacement."""
    wins = wins.astype(np.int64)
    return rng.hypergeometric(wins, gaps.PLAYOUTS - wins, keep) / keep


def sample(data: dict, extra: dict, share: int, keep: int) -> tuple[dict, dict]:
    """The first ``share``-th of each set of games, with thinned playouts."""
    rng = np.random.default_rng([11, share, keep])
    # The wins of value_gaps.py are one bit per playout, already averaged in two halves.
    mean = thin(np.rint(data["halves"].mean(0) * gaps.PLAYOUTS), keep, rng)
    rows = data["game"] < (data["game"].max() + 1) // share
    first = {k: v[rows] for k, v in data.items() if k != "halves"} | {"halves": mean[None, rows]}
    n = len(extra["wins"]) // share
    return first, {k: v[:n] for k, v in (extra | {"wins": thin(extra["wins"], keep, rng) * refit.PLAYOUTS}).items()}


def main() -> None:
    import torch
    torch.set_num_threads(2)
    gaps.SHARE = 1.  # The playouts stand in for games between Hard AIs, which would be trusted fully.
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted((gaps.OUT / "games").glob("*.npz"))
    cut = len(files) - gaps.TEST - gaps.VALIDATION
    data, held = gaps.load(files[:cut]), gaps.load(files[cut:-gaps.TEST])
    parts = [dict(np.load(p)) for p in sorted((refit.OUT / "games").glob("*.npz"))]
    extra = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    del parts

    def attempt(item: tuple) -> tuple:
        name, (share, keep) = item
        first, more = sample(data, extra, share, keep)
        *_, history = gaps.train(first, held, 0., True, more, epochs=3)
        best = max(history)
        row = dict(playouts=(len(first["value"]) + len(more["value"])) * keep, differences=best[0], positions=best[1], passes=history)
        print(name, json.dumps(row), flush=True)
        return name, row

    with ThreadPoolExecutor(4) as pool:
        result = dict(pool.map(attempt, FITS.items()))
    (OUT / "need.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
