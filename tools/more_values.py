"""Does a value network from twice the games beat today's Hard AI? This is the rl_v12 run.

tools/hard_values.py taught v11a-turns' values with 19 hours of games, and tools/value_size.py found that more games are
what still helps. Fixed before the first fit:
  * Data: the games of tools/hard_values.py, collected for 38 hours in all. The same recipe: 5 passes, a random board
    symmetry on every pass, and one training seed in 12 only chooses.
  * Three starts: runs/hard_values/value-final.npz (v11a-turns' values), the HeuristicBot-taught network and today's
    first network (v7a-trader).
  * Average: one more network, from the best of the three, learns the average of all three instead of the results.
    The probe saw averages gain a little offline, and one network costs no more time than today's.
  * The choosing games pick one of the four. Nothing else does.
  * CHECK: less squared error than value-final.npz on the held-out games, paired, whole 95% interval by game above zero.
    Otherwise the run stops.
  * PRIMARY: real games. v11a-turns with the new values against three v11a-turns, 1,200 fresh boards x 4 seats. Worth a
    release gate if it wins at least 26.5%. Every seat's opening comes from the same first network.

Nothing in runs/hard_values changes except its games.

    .venv\\Scripts\\python.exe tools/more_values.py run --workers 28
    .venv\\Scripts\\python.exe tools/more_values.py run --hours 0 --limit 60 --boards 2 --out runs/more_values_smoke
"""
import argparse
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

import hard_values as hard
import value_refit as refit
from catan.engine import Game
from catan.rl.league import Player
from catan.rl.release_gate import _CachedTrader
from catan.rl.rollout import check_values
from catan.rl.trading import room_moves

OUT = ROOT / "runs" / "more_values"
CHAMPION = ROOT / "checkpoints" / "v11a-turns" / "hard.npz"
TODAY = hard.OUT / "value-final.npz"
MATCH = 2_540_000_000_000
HOURS, BOARDS, BAR = 38., 1200, .265


def network(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def fit(out: Path, limit: int = 0) -> dict:
    """Train the four networks, keep the one the choosing games prefer and compare it with v11a-turns' values."""
    import torch
    import value_size as size

    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = sorted(int(p.stem) for p in (hard.OUT / "games").glob("*.npz"))
    seeds = set(seeds[:limit] if limit else seeds)
    data = size.load(hard.OUT / "games", lambda s: s in seeds and s % hard.CHOOSING)
    held = size.load(hard.OUT / "games", lambda s: s in seeds and s % hard.CHOOSING == 0)
    check = size.load(hard.OUT / "check", lambda s: True)
    # The positions stay in memory: twice the games no longer fit on the PC's graphics card.
    obs, won = torch.from_numpy(data.pop("obs")), torch.from_numpy(data["won"].astype(np.float32)).to(device)
    rows, steps = torch.arange(len(obs), device=device), size.PASSES * (len(obs) // size.BATCH)
    print(len(seeds), "games", len(obs), "positions", device, flush=True)

    def model(weights: dict) -> size.PolicyValue:
        made = size.load_model(ROOT / "checkpoints" / size.BASE / "best.pt")
        made.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
        return made.to(device)

    def train(name: str, start: dict, teachers: tuple = ()) -> None:
        fits[name] = size.fit(model(start), obs, won, rows, held, steps, 2e-4, device, teachers)
        print(name, fits[name][1], flush=True)

    fits: dict[str, tuple[dict, list]] = {}
    best = lambda: min(fits, key=lambda k: min(fits[k][1]))
    train("final", network(TODAY))
    train("heuristic-taught", hard.old_lesson())
    train("first", size.load_model(ROOT / "checkpoints" / size.BASE / "best.pt").cpu_weights())
    train("average", fits[best()][0], tuple(model(weights) for weights, _ in fits.values()))
    name = best()
    part = out / "value.part.npz"
    np.savez(part, **fits[name][0])
    part.replace(out / "value.npz")

    judged = torch.from_numpy(check["obs"])
    old = size.values(model(network(TODAY)), judged, device)
    leads = {k: hard.lead(check, size.values(model(weights), judged, device), old) for k, (weights, _) in fits.items()}
    return dict(games=len(seeds), train=len(won), choosing=len(held["won"]), check=len(check["won"]), chosen=name,
                passes={k: history for k, (_, history) in fits.items()}, leads=leads,
                sha256=sha256((out / "value.npz").read_bytes()).hexdigest(), goes_on=leads[name]["ci95"][0] > 0)


@lru_cache(None)
def trader(values: Path | None) -> _CachedTrader:
    """v11a-turns as the release gate plays it, with other values if a file is given."""
    bot = _CachedTrader(Player(CHAMPION, None))
    if values:
        # The negotiator holds the same planner, so it judges exchanges with these values too. The opening does not.
        bot.planner.weights = check_values(network(values), bot.weights)
    return bot


def match(seed: int, values: Path) -> dict:
    new, hard_ai, wins = trader(values), trader(None), []
    new.cache.clear(), hard_ai.cache.clear()
    for seat in range(4):
        game = Game.new(4, seed=seed, player_trades=True)
        while not game.is_over:
            moves = room_moves(game)
            actor = new if game.current_player == seat else hard_ai
            game.step(moves[0] if len(moves) == 1 else actor.act(game, moves))
        wins.append(game.winner == seat)
    return dict(seed=seed, rows=wins)


def matches(out: Path, boards: int, workers: int) -> dict:
    done = refit.spread(range(MATCH, MATCH + boards), workers, out / "match.jsonl", match, out / "value.npz")
    return refit.tally("match", done)


def run(args: argparse.Namespace) -> int:
    for path in (TODAY, CHAMPION):
        if not path.exists():
            raise SystemExit(f"Missing {path}")
    if not any((hard.OUT / "check").glob("*.npz")):
        raise SystemExit("The held-out games are missing")
    args.out.mkdir(parents=True, exist_ok=True)
    hard.gather(hard.OUT / "games", hard.SEEDS["games"], args.hours, args.workers)
    if not hard.step("fit", fit, args.out, args.limit, out=args.out)["goes_on"] and not args.limit:
        return hard.UNLUCKY
    rate = hard.step("match", matches, args.out, args.boards, args.workers, out=args.out)["rate"]
    return 0 if rate >= BAR and not args.limit else hard.UNLUCKY


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("run",))
    parser.add_argument("--hours", type=float, default=HOURS, help="collect until the games have had this much work")
    parser.add_argument("--limit", type=int, default=0, help="smoke test on this many games. It never passes")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--out", type=lambda x: Path(x).resolve(), default=OUT)
    return run(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
