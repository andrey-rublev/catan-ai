"""Run from the repository root with python -m tools.next63 [--smoke]."""
import argparse
from dataclasses import asdict, dataclass
from functools import lru_cache, partial
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import time

if __name__ in ("__main__", "__mp_main__"):
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np

from catan.engine import Game
from catan.rl import native
from catan.rl.evaluate import wilson
from catan.rl.next63 import DraftOpener, features, fit
from catan.rl.portable import PortableBot, export
from catan.rl.trading import room_moves

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "checkpoints/v11a-both/best.pt"
CHAMPION = "f2c2111b012c27c475f9531e554aad3c5942ab93aa1195b0dd4d2f3a45f334d4"


@dataclass(frozen=True)
class Plan:
    train: int = 2_701_000_000_000
    screen: int = 2_702_000_000_000
    match: int = 2_700_000_000_000
    pilot_games: int = 12_000
    total_games: int = 48_000
    screen_boards: int = 600
    match_boards: int = 2_400
    smoke: bool = False


FULL = Plan()
SMOKE = Plan(2_703_000_000_000, 2_703_000_001_000, 2_703_000_002_000, 1, 2, 1, 1, True)


def canonical(data: dict) -> bytes:
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def save(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(canonical(data) + b"\n")
    tmp.replace(path)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def prepare(folder: Path, plan: Plan) -> tuple[Path, dict]:
    """Freeze the champion, sources and clock before playing a single game."""
    if digest(CHECKPOINT) != CHAMPION:
        raise ValueError("Expected the released v11a-both checkpoint")
    if native._LIB is None:
        raise RuntimeError("The matching compiled rollout library must already be enabled")
    folder.mkdir(parents=True, exist_ok=True)
    rule_file = folder / "rule.json"
    saved = json.loads(rule_file.read_bytes()) if rule_file.exists() else None
    if saved is None and any((folder / name).exists() for name in ("train", "screen", "match", "summary.json")):
        raise ValueError("Existing results without a rule")
    started = saved["started"] if saved else time()
    path = CHECKPOINT.with_name("hard.npz")
    # The PC need only have best.pt. Reuse the exact released portable pair if present.
    if not (path.exists() and path.with_suffix(".json").exists()
            and digest(path.with_suffix(".json")) == "c210f8cef24c25b36747327fae7a0af8b62a4da0a68ac52d13f88f9b97210b3a"
            and digest(path) == "381a48af8d5f5b0c24e8e74c8e12b1c5420b8902c2adfb0f5626e6cfcd2f42ce"):
        path = folder / "hard.npz"
        if not saved:
            with TemporaryDirectory(dir=folder) as tmp:
                dest = Path(tmp) / path.name
                export(CHECKPOINT, dest)
                dest.replace(path)
                dest.with_suffix(".json").replace(path.with_suffix(".json"))
    sources = [Path(__file__), native.LIBRARY, native.SOURCE]
    for package in ("engine", "bots", "rl"):
        sources.extend(sorted((ROOT / "catan" / package).rglob("*.py")))
    rule = dict(plan=asdict(plan), champion=CHAMPION, python=sys.version, numpy=np.__version__,
                source={str(file.relative_to(ROOT)): digest(file) for file in sources},
                model=digest(path), manifest=digest(path.with_suffix(".json")), started=started)
    if saved is None:
        save(rule_file, rule)
    elif saved != rule:
        raise ValueError("Changed inputs or run mode, refusing to mix results")
    return path, rule


@lru_cache(maxsize=3)
def bot(path: Path, weights: tuple[float, ...] = ()) -> PortableBot:
    player = PortableBot(path, trades=True)
    if weights:
        player.planner.opener = DraftOpener(player.planner.opener, np.asarray(weights))
    return player


def play(seed: int, *, path: Path, weights: tuple[float, ...], seats: tuple[int, ...],
         smoke: bool = False) -> dict:
    """One training game or a rotation with a fresh public decision cache."""
    hard = bot(path)
    candidate = bot(path, weights) if weights else None
    winners, cache = [], {}
    for seat in seats if candidate else (-1,):
        game = Game.new(4, seed=seed, player_trades=True)
        while not game.is_over:
            moves = room_moves(game)
            if len(moves) == 1:
                action = moves[0]
            elif smoke and (game.state.turn or game.current_player != seat):
                # Cheap stand-ins outside the focal draft in the plumbing check.
                action = hard.planner.fast.act(game, moves)
            else:
                focal = game.current_player == seat and not game.state.turn
                key = focal, game.state.public_view(game.current_player), tuple(moves)
                if key not in cache:
                    cache[key] = (candidate if focal else hard).act(game, moves)
                action = cache[key]
            setup = not game.state.turn
            game.step(action)
            if not candidate and setup and game.state.turn:
                x = features(game.state.public_view(0))
        winners.append(game.winner)
    if not candidate:
        return dict(seed=seed, x=x.tolist(), winner=winners[0])
    return dict(seed=seed, seats=list(seats), winners=winners)


class Deadline(Exception):
    pass


def remaining(deadline: float) -> float:
    seconds = deadline - time()
    if seconds <= 0:
        raise Deadline
    return seconds


def collect(pool, folder: Path, path: Path, stage: str, start: int, count: int,
            deadline: float, lock: str, smoke: bool, weights: tuple[float, ...] = ()) -> list[dict]:
    """Parent alone publishes complete records. Reuse the pilot's training prefix."""
    directory = folder / stage
    directory.mkdir(exist_ok=True)
    files = {seed: directory / f"{seed}.json" for seed in range(start, start + count)}
    seats = (0, 1, 2, 3)
    if smoke:
        seats = (0,) if stage == "screen" else (3,)
    binding = sha256(canonical(dict(rule=lock, stage=stage, weights=weights, seats=seats))).hexdigest()
    missing = set(files)
    rows = {}

    def accept(row: dict, seed: int) -> None:
        if row["seed"] != seed or row["binding"] != binding:
            raise ValueError(f"Mismatched record for {seed}")
        if weights:
            if row["seats"] != list(seats) or len(row["winners"]) != len(seats):
                raise ValueError("Incomplete rotation")
            winners = row["winners"]
        else:
            winners = [row["winner"]]
            row["x"] = np.asarray(row["x"], dtype=float)
        if any(w not in (None, 0, 1, 2, 3) for w in winners):
            raise ValueError("Invalid winner")
        rows[seed] = row
        missing.remove(seed)

    for seed, file in files.items():
        if file.exists():
            accept(json.loads(file.read_bytes()), seed)
    print(stage, len(rows), "/", count, "resumed", flush=True)
    job = partial(play, path=path, weights=weights, seats=seats, smoke=smoke)
    iterator = pool.imap_unordered(job, sorted(missing))
    while missing:
        try:
            row = iterator.next(timeout=remaining(deadline))
        except mp.TimeoutError as exc:
            raise Deadline from exc
        seed = row["seed"]
        row["binding"] = binding
        accept(row.copy(), seed)
        save(files[seed], row)
        if len(rows) % 100 == 0 or not missing:
            print(stage, len(rows), "/", count, flush=True)
    remaining(deadline)
    return [rows[seed] for seed in files]


def train(rows: list[dict], path: Path, lock: str) -> tuple[float, ...]:
    decided = [r for r in rows if r["winner"] is not None]
    if not decided:
        raise ValueError("No decided training games")
    x = np.stack([r["x"] for r in decided])
    y = np.array([r["winner"] for r in decided])
    model = dict(rule=lock, games=len(rows), draws=len(rows) - len(decided),
                 data=sha256(x.tobytes() + y.tobytes()).hexdigest())
    if path.exists():
        saved = json.loads(path.read_bytes())
        coefficients = saved.pop("coefficients")
        if saved != model:
            raise ValueError("Training inputs changed")
    else:
        coefficients = fit(x, y).tolist()
        save(path, dict(**model, coefficients=coefficients))
    return tuple(coefficients)


def score(rows: list[dict]) -> dict:
    boards, seats = [], [0] * 4
    draws = games = 0
    for row in rows:
        won = 0
        for seat, winner in zip(row["seats"], row["winners"], strict=True):
            seats[seat] += int(winner == seat)
            won += int(winner == seat)
            draws += int(winner is None)
            games += 1
        boards.append(won / len(row["seats"]))
    wins = sum(seats)
    rate = wins / games
    error = 1.96 * float(np.std(boards, ddof=1)) / len(rows)**.5 if len(rows) > 1 else None
    return dict(boards=len(rows), games=games, wins=wins, rate=rate, per_seat=seats, draws=draws,
                wilson=wilson(wins, games), board95=None if error is None else [rate-error, rate+error])


def qualifies(result: dict, smoke: bool) -> bool:
    return (not smoke and result["games"] == 9600 and result["boards"] == 2400
            and result["wins"] >= 2496 and result["wilson"][0] > .25 and result["board95"][0] > .25)


def experiment(pool, folder: Path, path: Path, plan: Plan, rule: dict) -> dict:
    lock = sha256(canonical(rule)).hexdigest()
    summary = dict(rule=lock, champion="v11a-both", smoke=plan.smoke, passed=False,
                   player_trades=True, plan=asdict(plan))
    gather = partial(collect, pool, folder, path, lock=lock, smoke=plan.smoke)
    for stage, games, boards, hours in (
        ("screen", plan.pilot_games, plan.screen_boards, 5 + 50/60),
        ("match", plan.total_games, plan.match_boards, 23.75),
    ):
        deadline = rule["started"] + hours * 3600
        report = folder / f"{stage}.json"
        if report.exists():
            record = json.loads(report.read_bytes())
            if record["rule"] != lock:
                raise ValueError("Changed stage record")
        else:
            try:
                remaining(deadline)
                model_path = folder / f"{stage}-model.json"
                weights = train(gather("train", plan.train, games, deadline), model_path, lock)
                remaining(deadline)
                results = gather(stage, getattr(plan, stage), boards, deadline, weights=weights)
                record = dict(rule=lock, model=model_path.name, model_sha256=digest(model_path), **score(results))
                remaining(deadline)
                save(report, record)
            except Deadline:
                return dict(**summary, outcome=f"{stage}_timeout")
        if digest(folder / record["model"]) != record["model_sha256"]:
            raise ValueError("Changed candidate")
        summary[stage] = record
        if stage == "screen" and not plan.smoke and record["wins"] < 612:
            return dict(**summary, outcome="screen_missed")
    passed = qualifies(summary["match"], plan.smoke)
    summary.update(passed=passed, outcome="smoke" if plan.smoke else "release_gate" if passed else "match_missed")
    return summary


def run(folder: Path, plan: Plan, workers: int) -> dict:
    path, rule = prepare(folder, plan)
    end = folder / "summary.json"
    if end.exists():
        summary = json.loads(end.read_bytes())
        if summary["rule"] != sha256(canonical(rule)).hexdigest():
            raise ValueError("Wrong summary")
        return summary
    with mp.get_context("spawn").Pool(workers) as pool:
        summary = experiment(pool, folder, path, plan, rule)
    summary["elapsed_seconds"] = round(time() - rule["started"], 2)
    save(end, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=28)
    args = parser.parse_args()
    plan = SMOKE if args.smoke else FULL
    folder = ROOT / "runs/next63" / ("smoke" if args.smoke else "run")
    print(json.dumps(run(folder, plan, min(args.workers, 2) if plan.smoke else args.workers), indent=2))


if __name__ == "__main__":
    main()
