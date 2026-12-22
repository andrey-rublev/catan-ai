"""Duration-limited, trades-on SPSA. Restart the same command to resume."""
import argparse
from concurrent.futures import Executor
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from .league import Player, export
from .search import JointSearch, SearchConfig
from .train import run_directory, save, worker_pool
from .v7 import _csv, _digest, _read, save_json
from .v8_play import match, timing
from .v8_policy import DIGEST, PLAN, SOURCE, TRADE, parameters
from .v8_protocol import CHECK, HEAD, MAX_STEPS, MEDIUM, SCREEN, TIMER, TRAIN, Settings, freeze, passed
from .v8_spsa import NAMES, direction, perturb, schedule, update

ACTIVE = NAMES[:10]
GAIN = 2.


def _manifest(cfg: Settings, source: Path) -> dict:
    if _digest(source) != DIGEST:
        raise ValueError("Expected the released v6a-trader checkpoint")
    package = Path(__file__).resolve().parents[1]
    code = sha256()
    for name in ("rl", "bots", "engine"):
        for path in sorted((package / name).rglob("*.py")):
            code.update(path.relative_to(package).as_posix().encode())
            code.update(path.read_text(encoding="utf-8").encode())
    return dict(config=asdict(cfg), source_sha256=DIGEST, code_sha256=code.hexdigest(),
                active=list(ACTIVE), gain=GAIN, player_trades=True)


def _initialize(cfg: Settings, logs: Path, source: Path) -> tuple[Player, dict]:
    logs.mkdir(parents=True, exist_ok=True)
    path = logs / "v8.json"
    spec = _manifest(cfg, source)
    if path.exists():
        if _read(path) != spec:
            raise ValueError("Settings or inputs changed")
    elif any(p.name not in ("train.log", "v8.json.tmp") for p in logs.iterdir()):
        raise FileExistsError(logs)
    else:
        save_json(spec, path)
    player = export(source, logs / "champion.npz")
    if player.search != SearchConfig(samples=5, draft=True, adaptive=True, forecast=True,
                                    balanced_opening=True, endgame=True):
        raise ValueError("Unexpected champion planner")
    return player, spec


def _point(vector: np.ndarray) -> dict:
    return dict(zip(ACTIVE, vector.tolist(), strict=True))


def average(rows: list[dict], fraction: float = .5) -> np.ndarray:
    tail = rows[int(len(rows) * (1 - fraction)):]
    return np.mean([r["theta"] for r in tail], axis=0)


def _history(logs: Path, rows: list[dict]) -> None:
    _csv(logs, rows)
    save_json(dict(initial=parameters({}), history=[
        dict(generation=r["generation"], **parameters(_point(np.array(r["theta"])))) for r in rows
    ]), logs / "parameters.json")


def _budget(cfg: Settings, rows: list[dict]) -> bool:
    if cfg.smoke:
        return len(rows) < 2
    if not rows:
        return True
    cost = mean(r["training"]["seconds"] for r in rows[-8:])
    checks = [r["gate"] for r in rows if r["gate"]]
    game = (mean(c["seconds"]/c["games"] for c in checks[-3:]) if checks
            else cost / (6 * cfg.boards))
    remaining = 3 * 4 * cfg.screen_boards + 9600
    if (len(rows) + 1) % cfg.interval == 0:
        remaining += 4 * cfg.check_boards
    return rows[-1]["elapsed"] + 1.1 * (cost + game * remaining) + 120 < cfg.hours * 3600


def _anchor_boards(cfg: Settings, rows: list[dict]) -> int:
    """Reserve headroom below 15% if anchor games become unusually costly."""
    gates = [r["gate"] for r in rows if r["gate"]]
    if not gates:
        return cfg.check_boards
    period = sum(r["training"]["seconds"] for r in rows[-cfg.interval:])
    per_board = max(4 * g["seconds"] / g["games"] for g in gates[-3:])
    return min(cfg.check_boards, max(1, int(.12 * period / per_board)))


def _generation(pool: Executor, cfg: Settings, player: Player, rows: list[dict], logs: Path) -> None:
    start = perf_counter()
    i = len(rows)
    theta = np.array(rows[-1]["theta"]) if rows else np.zeros(len(ACTIVE))
    a, c = schedule(i, GAIN)
    signs = direction(len(ACTIVE), i)
    plus, minus = map(_point, perturb(theta, signs, c))
    result = match(pool, player, cfg.seed(TRAIN, i), cfg.boards, plus, minus)
    save_json(dict(plus=plus, minus=minus, winners=result.pop("winners"), seed=result["seed"]),
              logs / "boards" / f"{i+1:05}.json")
    score = (result["wins"] + .5 * result["draws"]) / result["games"]
    new = update(theta, signs, score, i, GAIN)
    elapsed = rows[-1]["elapsed"] if rows else 0.
    row = dict(generation=i+1, champion="v6a-trader", training=result, theta=new.tolist(),
               gain=a, radius=c, seed=result["seed"], gate=None, skipped=True, accepted=False)
    rows.append(row)
    if (i+1) % cfg.interval == 0:
        avg = _point(average(rows))
        gate = match(pool, player, cfg.seed(CHECK, i // cfg.interval), _anchor_boards(cfg, rows), avg)
        save_json(dict(point=avg, **gate), logs / "boards" / f"check-{i+1:05}.json")
        gate.pop("winners")
        row.update(gate=gate, skipped=False, wins=gate["wins"], drift=gate["high"] < .25)
    seconds = perf_counter() - start
    row.update(seconds=seconds, elapsed=elapsed+seconds)
    print(f"Generation {i+1} plus={score:.4f} anchor={row.get('wins')} elapsed={row['elapsed']:.1f}",
          flush=True)


def finalists(rows: list[dict], code: str) -> list[dict]:
    avg = average(rows)
    options = [avg, .5 * avg, average(rows, .25)]
    unique = []
    for vector in options:
        candidate = freeze(_point(vector), code)
        if all(candidate["parameters"] != other["parameters"] for other in unique):
            unique.append(candidate)
    return unique


def _finish(pool: Executor, cfg: Settings, logs: Path, player: Player, state: dict, code: str) -> None:
    path = logs / "progress.json"
    candidates, screens = state["finalists"], state["screens"]
    if candidates != finalists(state["rows"], code):
        raise ValueError("Frozen finalists changed")
    for i, candidate in enumerate(candidates):
        if i >= len(screens):
            result = match(pool, player, cfg.seed(SCREEN, i), cfg.screen_boards, candidate["point"])
            screens.append(dict(sha256=candidate["sha256"], **result))
            save_json(state, path)
        if screens[i]["sha256"] != candidate["sha256"]:
            raise ValueError("Screen mismatch")
    selected = max(range(len(screens)), key=lambda i: screens[i]["wins"])
    winner = candidates[selected]
    frozen = logs / "selected.json"
    if not frozen.exists():
        save_json(winner, frozen)
    if _read(frozen) != winner:
        raise ValueError("Frozen selection changed")
    if "selected" not in state:
        state.update(selected=selected, sha256=winner["sha256"])
        save_json(state, path)
    if state["selected"] != selected or state["sha256"] != winner["sha256"]:
        raise ValueError("Selection mismatch")

    confirmation = state["confirmation"]
    for name, start, count in (("champion", HEAD, 1200), ("heuristic", MEDIUM, 600),
                               ("control", MEDIUM, 600)):
        if name in confirmation:
            continue
        point = None if name == "control" else winner["point"]
        print(f"Confirming {winner['sha256']} vs {name}", flush=True)
        confirmation[name] = match(pool, player, cfg.seed(start), 1 if cfg.smoke else count,
                                   point, heuristic=start == MEDIUM,
                                   journal=logs / "boards" / f"{name}.json")
        save_json(state, path)


def _checkpoint(logs: Path, source: Path, player: Player, selected: dict) -> str | None:
    """Only the stock selective negotiator is representable by this release."""
    c = selected["parameters"]
    if any(c[k] != scale.center for k, scale in TRADE.items()):
        return None
    import torch
    data = torch.load(source, map_location="cpu", weights_only=True)
    planner = JointSearch(**(asdict(player.search) | {k: c[k] for k in PLAN}))
    data["search"] = asdict(planner)
    data["metrics"] = {"v8": selected}
    save(data, logs / "best.pt")
    return "best.pt"


def pipeline(cfg: Settings, run: str, root: Path = Path(".")) -> dict:
    import torch
    torch.set_num_threads(1)
    run_directory(root, run)
    logs = root / "runs" / run
    source = root / SOURCE
    player, spec = _initialize(cfg, logs, source)
    progress, summary = logs / "progress.json", logs / "summary.json"
    state = _read(progress) if progress.exists() else dict(rows=[], screens=[], confirmation={})
    rows = state["rows"]
    _history(logs, rows)
    if summary.exists():
        return _read(summary)
    (logs / "boards").mkdir(exist_ok=True)
    with worker_pool(cfg.workers) as pool:
        if "finalists" not in state:
            while len(rows) < MAX_STEPS and _budget(cfg, rows):
                _generation(pool, cfg, player, rows, logs)
                save_json(state, progress)
                _history(logs, rows)
            state["finalists"] = finalists(rows, spec["code_sha256"])
            save_json(state, progress)
        _finish(pool, cfg, logs, player, state, spec["code_sha256"])

    winner = state["finalists"][state["selected"]]
    confirm = state["confirmation"]
    if "timing" not in confirm:
        with worker_pool(1) as pool:
            confirm["timing"] = pool.submit(timing, player, winner["point"], cfg.seed(TIMER),
                                            2 if cfg.smoke else 20).result()
        save_json(state, progress)
    if spec != _manifest(cfg, source) or _read(logs / "selected.json") != winner:
        raise ValueError("Inputs or frozen selection changed")
    confirm["passed"] = passed(cfg, confirm)
    checkpoint = _checkpoint(logs, source, player, winner) if confirm["passed"] else None
    checks = sum(r["gate"]["seconds"] for r in rows if r["gate"])
    final = sum(r["seconds"] for r in state["screens"])
    final += sum(confirm[k]["seconds"] for k in ("champion", "heuristic", "control", "timing"))
    result = dict(**state, generations=len(rows), accepted=[], published=False, smoke=cfg.smoke,
                  checkpoint=checkpoint, training_seconds=rows[-1]["elapsed"], check_seconds=checks,
                  match_seconds=checks+final, elapsed=rows[-1]["elapsed"]+final,
                  needs_serving_changes=confirm["passed"] and checkpoint is None, **spec)
    save_json(result, summary)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--hours", type=float, default=20.)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    result = pipeline(Settings(args.workers, args.hours, args.smoke), args.run)
    print(f"Finished {result['generations']} iterations, selected={result['sha256']}, "
          f"passed={result['confirmation']['passed']}, checkpoint={result['checkpoint']}")


if __name__ == "__main__":
    main()
