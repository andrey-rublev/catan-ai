"""Run from the repository root with python -m tools.next59. No installation or release."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache, partial
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import sys
from time import perf_counter


def limit_cpu() -> None:
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    if os.name == "nt":
        import ctypes
        if not ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000):
            raise ctypes.WinError()
    elif os.nice(0) < 5:
        os.nice(5)


if __name__ in ("__main__", "__mp_main__"):
    limit_cpu()

import numpy as np

from catan.bots import HeuristicBot
from catan.engine import Game, Phase, actions as A
from catan.rl.evaluate import wilson
from catan.rl.trading import room_moves
from tools.next59_search import WEIGHTS, FinishPlanner, action, finishes, late, make_bot

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "next59"
PROBE = 2_645_000_000_000
FIT = 2_641_000_000_000
SCREEN = 2_642_000_000_000
MATCH = 2_650_000_000_000
SMOKE = 2_643_000_010_000
TIMING = 2_644_000_006_000
JUDGMENTS = 256


@lru_cache(maxsize=4)
def bots(path: Path, budget: str, weight: float):
    return make_bot(path, budget), make_bot(path, budget, weight)


def sample(path: Path, budget: str, seed: int, weights: tuple[float, ...]) -> dict:
    hard, candidate = bots(path, budget, .5)
    planner: FinishPlanner = candidate.planner
    game = Game.new(4, seed=seed, player_trades=True)
    gains, changes = [0] * len(weights), [0] * len(weights)
    last, turns, finals = -1, 0, 0
    while not game.is_over:
        s, moves = game.state, room_moves(game)
        if s.phase == Phase.MAIN and s.pending_offer is None and s.turn != last:
            legal = [m for m in moves if m < A.ACTION_SPACE_SIZE]
            if len(legal) > 1:
                last = s.turn
                view = s.public_view(game.current_player)
                if late(view):
                    turns += 1
                    final = planner.final(view, legal, control=True)
                    if not isinstance(final, int):
                        finals += 1
                        base = final.pick(planner.config, 0)
                        picks = [final.pick(planner.config, w) for w in weights]
                        changed = [i for i, arm in enumerate(picks) if action(arm) != action(base)]
                        if changed:
                            arms = [base, *(picks[i] for i in changed)]
                            rng = Random(f"judge59:{seed}:{last}")
                            wins = finishes(view, arms, JUDGMENTS, rng).sum(0)
                            for j, i in enumerate(changed, 1):
                                gains[i] += int(wins[j] - wins[0])
                                changes[i] += 1
        game.step(moves[0] if len(moves) == 1 else hard.act(game, moves))
    return dict(seed=seed, turns=turns, finals=finals, changes=changes, gains=gains)


def match_board(path: Path, budget: str, seed: int, weight: float, *, smoke: bool = False) -> dict:
    hard, candidate = bots(path, budget, weight)
    cache, winners = {}, []
    seats = [seed % 2 + 2 * int(seed >= SMOKE + 2000)] if smoke else list(range(4))
    for seat in seats:
        game = Game.new(4, seed=seed, player_trades=True)
        while not game.is_over:
            moves = room_moves(game)
            if len(moves) == 1:
                game.step(moves[0])
                continue
            focal = game.current_player == seat
            key = focal, game.state.public_view(game.current_player), tuple(moves)
            if key not in cache:
                cache[key] = (candidate if focal else hard).act(game, moves)
            game.step(cache[key])
        winners.append(game.winner)
    return dict(seed=seed, seats=seats, winners=winners)


def interval(values: list[float]) -> dict:
    mean = float(np.mean(values))
    radius = float(1.96 * np.std(values, ddof=1) / len(values)**.5)
    return dict(mean=mean, lower=mean - radius, upper=mean + radius)


def select(rows: list[dict], weights: tuple[float, ...]) -> dict:
    estimates = [dict(weight=w, changed=sum(r["changes"][i] for r in rows),
                      **interval([r["gains"][i] / (JUDGMENTS * 4) for r in rows]))
                 for i, w in enumerate(weights)]
    best = max(estimates, key=lambda item: item["mean"])
    return dict(boards=len(rows), turns=sum(r["turns"] for r in rows), finals=sum(r["finals"] for r in rows),
                estimates=estimates, weight=best["weight"], positive=best["mean"] > 0, clear=best["lower"] > 0)


def score(rows: list[dict], *, smoke: bool = False) -> dict:
    rotations = 1 if smoke else 4
    counts = []
    for row in rows:
        seats = row["seats"]
        if (len(seats) != rotations or len(row["winners"]) != rotations
                or (not smoke and seats != list(range(4)))):
            raise ValueError("Incomplete seat rotation")
        counts.append(sum(w == i for i, w in zip(seats, row["winners"])))
    wins, games = sum(counts), rotations * len(rows)
    bounds = wilson(wins, games)
    return dict(wins=wins, games=games, rate=wins / games, wilson=bounds,
                board=interval([n / rotations for n in counts]))


def verdict(result: dict) -> bool:
    return (result["games"] >= 4800 and result["rate"] >= .265 and result["wilson"][0] > .25)


def save(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def freeze(folder: Path, rule: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "rule.json"
    if target.exists():
        if json.loads(target.read_text(encoding="utf-8")) != rule:
            raise ValueError("Run inputs changed. Refusing to reuse these seeds.")
    elif any(folder.iterdir()):
        raise ValueError("Missing rule in nonempty run directory")
    else:
        save(target, rule)


def collect(pool: ProcessPoolExecutor, folder: Path, job, path: Path, budget: str,
            start: int, n: int, param: float | tuple[float, ...]) -> list[dict]:
    folder.mkdir(exist_ok=True)
    pending, rows = {}, {}
    clock = perf_counter()
    for seed in range(start, start + n):
        file = folder / f"{seed}.json"
        if file.exists():
            row = json.loads(file.read_text(encoding="utf-8"))
            if row["seed"] != seed or row["param"] != (list(param) if isinstance(param, tuple) else param):
                raise ValueError(f"Wrong board or settings in {file}")
            rows[seed] = row
        else:
            pending[pool.submit(job, path, budget, seed, param)] = file
    for future in as_completed(pending):
        row = future.result()
        row["param"] = param
        save(pending[future], row)
        rows[row["seed"]] = row
        if len(rows) % 10 == 0 or len(rows) == n:
            print(folder.name, len(rows), "/", n, round(perf_counter() - clock, 1), "s", flush=True)
    return [rows[i] for i in range(start, start + n)]


def run(folder: Path, path: Path, budget: str, workers: int, mode: str) -> dict:
    smoke = mode == "smoke"
    probe = mode == "probe"
    weights = (.5,) if probe else WEIGHTS
    with ProcessPoolExecutor(max_workers=workers, initializer=limit_cpu) as pool:
        start, count = (PROBE, 48) if probe else (SMOKE, 2) if smoke else (FIT, 256)
        selection = select(collect(pool, folder / "fit", sample, path, budget, start, count, weights), weights)
        result = dict(mode=mode, selection=selection, passed=False)
        save(folder / "selection.json", selection)
        print(json.dumps(selection), flush=True)
        if probe or (not smoke and not selection["clear"]):
            return result
        for name, seed, boards, offset in (("screen", SCREEN, 300, 1000), ("match", MATCH, 1200, 2000)):
            start, count = (SMOKE + offset, 2) if smoke else (seed, boards)
            job = partial(match_board, smoke=smoke)
            rows = collect(pool, folder / name, job, path, budget, start, count, selection["weight"])
            report = score(rows, smoke=smoke)
            result[name] = report
            save(folder / f"{name}.json", report)
            if name == "screen" and not smoke and report["rate"] < .255:
                return result
        result["passed"] = not smoke and verdict(result["match"])
        return result


def timing(path: Path, budget: str) -> dict:
    from catan.rl.serving import _pin
    _pin()
    bot, rival = make_bot(path, budget, .5), HeuristicBot()
    calls = {"trade": [], "build": []}
    for i in range(20):
        game = Game.new(4, seed=TIMING + i, player_trades=True)
        while not game.is_over:
            moves = room_moves(game)
            if game.current_player == i % 4:
                t = perf_counter()
                chosen = bot.act(game, moves)
                ms = (perf_counter() - t) * 1000
                if len(moves) > 1:
                    if max(moves) >= A.OFFER:
                        calls["trade"].append(ms)
                    if game.state.pending_offer is None:
                        calls["build"].append(ms)
            else:
                chosen = rival.act(game, moves)
            game.step(chosen)
    return {k: dict(n=len(v), p95=float(np.percentile(v, 95))) for k, v in calls.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "probe", "timing", "run"))
    parser.add_argument("--champion", type=Path, required=True, help="portable hard.npz or best.pt")
    parser.add_argument("--budget", choices=("fast", "large", "huge", "deep"), required=True)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 33))
    args = parser.parse_args()
    path, mode = args.champion.resolve(), args.mode
    folder = OUT / {"probe": "probe-200", "timing": "timing-200", "smoke": "smoke-v2", "run": "run"}[mode]
    if args.budget == "deep":  # Hard since v11a-both. The candidate keeps this budget and adds the finishes.
        folder = folder.with_name(mode + "-deep")
    source = [*sorted((ROOT / "catan" / "rl").glob("*.py")), *sorted((ROOT / "catan" / "engine").glob("*.py")),
              *sorted((ROOT / "catan" / "bots").glob("*.py")), ROOT / "catan/rl/native_rollout.c",
              ROOT / "catan/rl/native_rollout.dll", ROOT / "tools/next59.py", ROOT / "tools/next59_search.py"]
    rule = dict(mode=mode, budget=args.budget, champion=digest(path), numpy=np.__version__,
                python=sys.version, code={str(p.relative_to(ROOT)): digest(p) for p in source},
                seeds=dict(probe=PROBE, fit=FIT, screen=SCREEN, match=MATCH, smoke=SMOKE, timing=TIMING),
                weights=list(WEIGHTS), screen_wins=306, match_games=4800, rate=.265, lower=.25)
    if path.suffix == ".npz":
        rule["metadata"] = digest(path.with_suffix(".json"))
    elif path.suffix != ".pt":
        parser.error("Expected a .pt or .npz file")
    if mode in ("probe", "timing", "smoke") and args.workers > 4:
        parser.error("Use at most four workers for laptop checks")
    if path.suffix == ".npz":
        make_bot(path, args.budget)
    freeze(folder, rule)
    if path.suffix == ".pt":
        from catan.rl.portable import export
        export(path, folder / "champion.npz")
        path = folder / "champion.npz"
        make_bot(path, args.budget)
    result = timing(path, args.budget) if mode == "timing" else run(folder, path, args.budget, args.workers, mode)
    save(folder / "result.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
