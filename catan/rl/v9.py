"""Continuous trades-on expert iteration. Resume with the identical command."""
import argparse
import os
from concurrent.futures import Executor
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from .league import Player, export
from .search import SearchConfig
from .train import run_directory, worker_pool
from .v7 import (STRIDE, Settings as V7, _csv, _digest, _prune, _read, check_ranges,
                 replay_sample, rollback, save_json)
from .v8_policy import DIGEST, SOURCE
from .v9_gate import CLOCK, HARD, MEDIUM, MODE, SCREEN, evaluate, field, finish, freeze

TRAIN, CHECK, SAMPLE, LEARN = (i * 10**9 for i in (1410, 1420, 1430, 1440))
DEFAULT = (SOURCE.as_posix(), DIGEST)
PLANNER = SearchConfig(samples=5, draft=True, forecast=True, adaptive=True,
                       balanced_opening=True, endgame=True)


@dataclass(frozen=True)
class Settings(V7):
    start: tuple[str, str] = DEFAULT
    champion: tuple[str, str] = DEFAULT
    fraction: float = 1.
    scale: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        if ((self.width, self.blocks, self.fraction, self.scale, self.openings) != (512, 4, 1., 1, 1)
                or self.workers > 28):
            raise ValueError("Use the released planner and architecture")
        check_ranges(self.ranges())

    def ranges(self) -> list[range]:
        return [range(self.seed(base), self.seed(base, count)) for base, count in (
            (TRAIN, self.generations), (CHECK, self.generations), (SAMPLE, self.generations),
            (LEARN, self.generations), (SCREEN, 3), (HARD, 1), (MEDIUM, 1), (CLOCK, 1))]


def initialize(cfg: Settings, logs: Path) -> tuple[Player, Player]:
    from .model import load_model

    logs.mkdir(parents=True, exist_ok=True)
    for name, digest in (cfg.start, cfg.champion):
        path = Path(name)
        if _digest(path) != digest:
            raise ValueError(f"SHA-256 mismatch for {name}")
        model = load_model(path)
        if (model.search != PLANNER or model.trade_search != MODE or model.hidden != 512
                or model.arch != {"blocks": 4}):
            raise ValueError(f"Unexpected trader preset for {name}")
    code = sha256()
    package = Path(__file__).resolve().parents[1]
    for folder in ("rl", "bots", "engine"):
        for path in sorted((package / folder).rglob("*.py")):
            code.update(path.relative_to(package).as_posix().encode())
            code.update(path.read_text(encoding="utf-8").encode())
    manifest = logs / "v9.json"
    config = dict(asdict(cfg), start=list(cfg.start), champion=list(cfg.champion))
    spec = dict(config=config, code_sha256=code.hexdigest(), player_trades=True)
    if manifest.exists():
        if _read(manifest) != spec:
            raise ValueError("Settings or inputs changed")
    elif any(p.name not in ("train.log", "v9.json.tmp") for p in logs.iterdir()):
        raise FileExistsError(logs)
    else:
        save_json(spec, manifest)
    return (export(Path(cfg.start[0]), logs / "initial.npz"),
            export(Path(cfg.champion[0]), logs / "champion.npz"))


def check_cost(cfg: Settings, rows: list[dict]) -> float:
    gates = [r["gate"] for r in rows if r["gate"]]
    return max((r["seconds"]/r["games"] for r in gates[-3:]), default=.27*28/cfg.workers)


def budget(cfg: Settings, rows: list[dict]) -> bool:
    if not rows:
        return True
    work = max(r["seconds"] - (r["gate"] or {}).get("seconds", 0) for r in rows[-4:])
    matches = 3 * cfg.screen_games + cfg.confirm_games[0] + 2 * cfg.confirm_games[1]
    if (len(rows)+1) % cfg.interval == 0:
        matches += cfg.gate_games
    reserve = 1.1 * (work + matches*check_cost(cfg, rows)) + 120
    return rows[-1]["elapsed"] + reserve < cfg.hours * 3600


def check_games(cfg: Settings, rows: list[dict], current_work: float) -> int:
    if cfg.smoke:
        return cfg.gate_games
    work = current_work + sum(r["seconds"] for r in rows[len(rows)+1-cfg.interval:])
    return min(cfg.gate_games, 4 * int(.17 * work / (4 * check_cost(cfg, rows))))


def generation(pool: Executor, cfg: Settings, logs: Path, players: tuple[Player, Player],
               state: dict) -> None:
    from .v7_train import train
    from .v9_play import generate

    start = perf_counter()
    initial, champion = players
    rows, current = state["rows"], state["current"]
    n = len(rows)+1
    source = logs / str(current) / "candidate.pt" if current else Path(cfg.start[0])
    teacher = Player(source.with_suffix(".npz"), initial.search) if current else initial
    dest = logs / str(n) / "candidate.pt"
    seed = cfg.seed(TRAIN, n-1)
    print(f"Generation {n} from {current}, seed {seed}", flush=True)
    play = generate(pool, dest.parent / "replay", teacher, seed, cfg.games, cfg.workers)
    window = (state["window"] + [n])[-cfg.replay:]
    paths = replay_sample(logs, window, cfg.passes, cfg.seed(SAMPLE, n-1))
    stats = train(cfg, source, dest, paths, n, cfg.seed(LEARN, n-1))
    print(play, stats, flush=True)
    candidate = export(dest, dest.with_suffix(".npz"))
    gate = None
    if n % cfg.interval == 0:
        count = check_games(cfg, rows, perf_counter()-start)
        if count:
            gate = field(pool, (candidate, champion), cfg.seed(CHECK, n-1), count)
            print(gate, flush=True)
    drift = bool(gate and rollback(gate["wins"], gate["games"]))
    if drift:
        state.update(current=state["good"], window=state["good_window"])
    else:
        state.update(current=n, window=window)
        if gate:
            state.update(good=n, good_window=window)
    seconds = perf_counter()-start
    rows.append(dict(generation=n, champion=current or cfg.start[0], skipped=gate is None,
                     wins=gate["wins"] if gate else None, accepted=bool(gate) and not drift,
                     rollback=drift, current=state["current"], training={**play, **stats},
                     seconds=seconds, elapsed=seconds + (rows[-1]["elapsed"] if rows else 0.),
                     seed=seed, gate=gate))
    checked = [r for r in rows if r["accepted"]]
    if checked:
        best = max(checked, key=lambda r: (r["gate"]["rate"], r["generation"]))
        state["snapshots"] = sorted({best["generation"], *(r["generation"] for r in checked[-3:])})
    print(f"Next teacher {state['current']}, elapsed {rows[-1]['elapsed']:.1f}s", flush=True)


def pipeline(cfg: Settings, run: str, root: Path = Path(".")) -> dict:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    run_directory(root, run)
    logs = root / "runs" / run
    torch.set_num_threads(1)
    if cfg.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.use_deterministic_algorithms(True)
    players = initialize(cfg, logs)
    progress = logs / "progress.json"
    state = (_read(progress) if progress.exists() else
             dict(rows=[], current=0, good=0, window=[], good_window=[], snapshots=[], screens=[]))
    rows = state["rows"]
    _csv(logs, rows)
    if (logs / "summary.json").exists():
        return _read(logs / "summary.json")
    _prune(logs, state)
    offset = cfg.seed(0)
    with worker_pool(cfg.workers) as pool:
        if "finalists" not in state:
            while len(rows) < cfg.generations and budget(cfg, rows):
                generation(pool, cfg, logs, players, state)
                save_json(state, progress)
                _csv(logs, rows)
                _prune(logs, state)
            state["finalists"] = freeze(logs, state)
            save_json(state, progress)
        if not state["finalists"]:
            result = dict(state, generations=len(rows), selected=None, checkpoint=None,
                          confirmation=dict(passed=False, reason="Rolled back to start"))
            save_json(result, logs / "summary.json")
            return result
        evaluate(pool, logs, state, players[1], offset, cfg.screen_games, cfg.smoke)
    return finish(logs, state, offset, cfg.smoke)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    for name in ("start", "champion"):
        parser.add_argument("--"+name, nargs=2, metavar=("PATH", "SHA256"), default=DEFAULT)
    for name in ("device", "workers", "hours", "generations", "games", "interval",
                 "gate_games", "screen_games", "lr", "passes", "batch", "root_weight"):
        default = getattr(Settings, name)
        parser.add_argument("--"+name.replace("_", "-"), type=type(default), default=default)
    parser.add_argument("--smoke", action="store_true")
    args = vars(parser.parse_args())
    run = args.pop("run")
    for name in ("start", "champion"):
        args[name] = tuple(args[name])
    result = pipeline(Settings(**args), run)
    print(result["selected"], result["confirmation"], flush=True)


if __name__ == "__main__":
    main()
