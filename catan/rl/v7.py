"""Continuous EMA expert iteration with periodic drift checks and frozen selection."""
import argparse
import hashlib
from concurrent.futures import Executor
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from random import Random
from time import perf_counter, sleep
from typing import Callable

from .evaluate import wilson
from .league import Player, export, match
from .search import SearchConfig
from .train import run_directory, save, save_json as _save_json, worker_pool
from .v6 import STRIDE, _csv as _write_csv, _expire, _read
from .v7_play import generate

BASE = "v3a-combined"
TRAIN, PERIODIC, SCREEN, CONFIRM = (i * 10**9 for i in (700, 720, 740, 760))
CHAMPION_GAMES, HEURISTIC_GAMES = 4800, 2400


def _retry(write: Callable, *args) -> None:
    """Windows readers may briefly hold an open handle across atomic replace."""
    for delay in (.05, .1, .2, .4, .8, 1.6):
        try:
            write(*args)
            return
        except PermissionError:
            sleep(delay)
    write(*args)


def save_json(data: dict, path: Path) -> None:
    _retry(_save_json, data, path)


def _csv(logs: Path, rows: list[dict]) -> None:
    _retry(_write_csv, logs, rows)


def check_ranges(ranges: list[range]) -> None:
    ordered = sorted(ranges, key=lambda r: r.start)
    if (any(not r or r.step != 1 for r in ordered)
            or any(a.stop > b.start for a, b in zip(ordered, ordered[1:]))):
        raise ValueError("Invalid or overlapping seed ranges")


@dataclass(frozen=True)
class Settings:
    workers: int = 28
    device: str = "cuda"
    hours: float = 20.
    generations: int = 9999
    games: int = 1120
    fraction: float = .6
    scale: int = 2
    openings: int = 1
    replay: int = 12
    passes: int = 6
    batch: int = 1024
    lr: float = .0001
    decay_steps: int = 350000
    ema: float = .995
    root_weight: float = .5
    width: int = 512
    blocks: int = 4
    interval: int = 8
    gate_games: int = 1200
    screen_games: int = 800
    smoke: bool = False

    def __post_init__(self) -> None:
        if not (self.device in ("cuda", "cpu") and 1 <= self.generations <= 10000
                and 1 <= self.games <= STRIDE and min(self.workers, self.batch, self.interval) > 0
                and 1 <= self.passes <= self.replay <= 20 and self.decay_steps > 150
                and self.width >= 512 and self.blocks >= 4
                and all(isfinite(x) and x > 0 for x in (self.hours, self.lr))
                and 0 <= self.ema < 1 and 0 <= self.root_weight <= 1 and 0 <= self.fraction <= 1
                and self.scale in (1, 2, 4) and self.openings in (1, 2, 4)
                and (not self.smoke or self.device == "cpu")):
            raise ValueError("Invalid v7 settings")
        for count in (self.gate_games, self.screen_games, *self.confirm_games):
            if count < 4 or count > STRIDE or count % 4:
                raise ValueError("Use complete four-seat rotations")
        # Reserve the full span, including gaps between generations.
        check_ranges([range(TRAIN, TRAIN + self.generations * STRIDE),
                      range(PERIODIC, PERIODIC + (1+self.generations//self.interval) * STRIDE),
                      range(SCREEN, SCREEN + 3 * STRIDE),
                      range(CONFIRM, CONFIRM + self.confirm_games[0]//4),
                      range(CONFIRM + STRIDE, CONFIRM + STRIDE + self.confirm_games[1]//4)])

    @property
    def confirm_games(self) -> tuple[int, int]:
        return (4, 4) if self.smoke else (CHAMPION_GAMES, HEURISTIC_GAMES)

    def seed(self, base: int, index: int = 0) -> int:
        # Never spend a production confirmation board in a smoke run.
        return base + index * STRIDE + (100_000_000_000 if self.smoke else 0)


def rollback(wins: int, games: int) -> bool:
    return wilson(wins, games)[1] < .25


def replay_sample(logs: Path, window: list[int], passes: int, seed: int) -> list[Path]:
    """Always learn fresh shards once. Uniformly sample older shards without replacement."""
    from .v6_train import replay_paths
    groups = [replay_paths(logs, n, 1) for n in window]
    fresh = groups.pop()
    older = [p for group in groups for p in group]
    count = min(len(older), (passes - 1) * len(fresh))
    return fresh + Random(seed).sample(older, count)


def _field(pool: Executor, cfg: Settings, candidate: Player, rival: Player,
           games: int, seed: int) -> dict:
    if not candidate.search or (rival.weights and rival.search != candidate.search):
        raise ValueError("Expected matching serving presets")
    name = BASE if rival.weights else "heuristic"
    report = match(pool, cfg.workers, {"candidate": candidate, name: rival},
                   ["candidate", name, name, name], games, seed)
    return dict(**report["table"]["candidate"], games=games, seed=seed, opponent=name,
                seconds=report["seconds"], draws=report["draws"])


def _source(logs: Path, n: int) -> Path:
    return logs / str(n) / "candidate.pt" if n else logs.parent.parent / "checkpoints" / BASE / "best.pt"


def _player(logs: Path, n: int, champion: Player) -> Player:
    return Player(_source(logs, n).with_suffix(".npz"), champion.search) if n else champion


def _prune(logs: Path, state: dict) -> None:
    keep = {state["current"], *state["snapshots"]}
    replay = set(state["window"] + state["good_window"])
    for folder in logs.iterdir():
        if folder.name.isdecimal() and folder.is_dir():
            n = int(folder.name)
            if n not in replay:
                for path in (folder / "replay").glob("*.tmp"):
                    path.unlink()
                _expire(logs, n)
            if n not in keep:
                for suffix in (".pt", ".npz", ".tmp"):
                    (folder / ("candidate" + suffix)).unlink(missing_ok=True)
            if n not in keep and n not in replay:
                folder.rmdir()


def _initialize(logs: Path, cfg: Settings) -> Player:
    source = _source(logs, 0)
    manifest = logs / "v7.json"
    spec = dict(config=asdict(cfg), sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    if manifest.exists():
        if spec != _read(manifest):
            raise ValueError("Settings or source changed. Use a new run.")
    elif any(p.name not in ("train.log", "v7.json.tmp") for p in logs.iterdir()):
        raise FileExistsError(logs)
    else:
        save_json(spec, manifest)
    player = export(source, logs / "champion.npz")
    if player.search != SearchConfig(samples=5, draft=True, forecast=True, adaptive=True,
                                    balanced_opening=True, endgame=True):
        raise ValueError("Expected original v3a-combined serving configuration")
    return player


def _budget(cfg: Settings, rows: list[dict]) -> bool:
    if not rows:
        return True
    gates = [r["gate"] for r in rows if r["gate"]]
    cost = (max(r["seconds"]/r["games"] for r in gates[-3:]) if gates
            else .15 * 28 / cfg.workers)
    count = 3 * cfg.screen_games + sum(cfg.confirm_games)
    if (len(rows) + 1) % cfg.interval == 0:
        count += cfg.gate_games
    work = max(r["seconds"] - (r["gate"] or {}).get("seconds", 0) for r in rows[-3:])
    return rows[-1]["elapsed"] + work + count * cost < cfg.hours * 3600


def _generation(pool: Executor, cfg: Settings, logs: Path, champion: Player, state: dict) -> None:
    from .v7_train import train

    start = perf_counter()
    n = len(state["rows"]) + 1
    current = state["current"]
    seed = cfg.seed(TRAIN, n - 1)
    destination = _source(logs, n)
    print(f"Generation {n}, teacher={current or BASE}", flush=True)
    play = generate(pool, destination.parent / "replay", _player(logs, current, champion),
                    seed, cfg.games, cfg.workers, cfg.fraction, cfg.scale, cfg.openings)
    print(play, flush=True)
    window = (state["window"] + [n])[-cfg.replay:]
    paths = replay_sample(logs, window, cfg.passes, seed)
    stats = train(cfg, _source(logs, current), destination, paths, n, seed)
    print(stats, flush=True)
    candidate = export(destination, destination.with_suffix(".npz"))
    gate = None
    if n % cfg.interval == 0:
        gate = _field(pool, cfg, candidate, champion, cfg.gate_games,
                      cfg.seed(PERIODIC, n//cfg.interval - 1))
    drift = gate is not None and rollback(gate["wins"], gate["games"])
    if drift:
        state.update(current=state["good"], window=state["good_window"])
    else:
        state.update(current=n, window=window)
        if gate:
            state.update(good=n, good_window=window, snapshots=(state["snapshots"] + [n])[-3:])
    seconds = perf_counter() - start
    rows = state["rows"]
    elapsed = seconds + (rows[-1]["elapsed"] if rows else 0.)
    rows.append(dict(generation=n, champion=current or BASE, skipped=gate is None,
                     wins=gate["wins"] if gate else None, accepted=bool(gate) and not drift,
                     rollback=drift, current=state["current"], training={**play, **stats},
                     seconds=seconds, elapsed=elapsed, seed=seed, gate=gate))
    print(f"Generation {n}, rollback={drift}, next={state['current']}, elapsed={elapsed:.1f}", flush=True)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finish(pool: Executor, cfg: Settings, logs: Path, champion: Player, state: dict) -> dict:
    import torch

    progress = logs / "progress.json"
    screens = state["screens"]
    for i, n in enumerate(state["finalists"]):
        if i < len(screens):
            continue
        result = _field(pool, cfg, _player(logs, n, champion), champion, cfg.screen_games,
                        cfg.seed(SCREEN, i))
        screens.append(dict(generation=n, sha256=_digest(_source(logs, n)), **result))
        save_json(state, progress)
    if "selected" not in state:
        # Latest wins ties. Persist the choice before any confirmation board is played.
        winner = max(screens, key=lambda s: (s["wins"], s["generation"]))
        state.update(selected=winner["generation"], sha256=winner["sha256"])
        save_json(state, progress)
    selected = state["selected"]
    path = _source(logs, selected)
    if _digest(path) != state["sha256"]:
        raise ValueError("Frozen candidate changed")
    data = torch.load(path, map_location="cpu", weights_only=True)
    candidate_path = logs / "selected.pt"
    save({k: data[k] for k in ("model", "arch", "hidden", "search", "update") if k in data},
         candidate_path)
    player = export(candidate_path, logs / "selected.npz")
    confirm = state.setdefault("confirmation", {})
    for i, (field, rival) in enumerate((("champion", champion), ("heuristic", Player()))):
        if field not in confirm:
            confirm[field] = _field(pool, cfg, player, rival, cfg.confirm_games[i],
                                    cfg.seed(CONFIRM, i))
            save_json(state, progress)
    confirm["passed"] = (not cfg.smoke and selected != 0 and confirm["champion"]["low"] > .25
                         and confirm["heuristic"]["rate"] >= .46)
    checkpoint = None
    if confirm["passed"]:
        checkpoint = "best.pt"
        save(torch.load(candidate_path, map_location="cpu", weights_only=True), logs / checkpoint)
    rows = state["rows"]
    final_seconds = sum(r["seconds"] for r in screens + [confirm["champion"], confirm["heuristic"]])
    match_seconds = final_seconds + sum(r["gate"]["seconds"] for r in rows if r["gate"])
    result = dict(**state, generations=len(rows), accepted=[r["generation"] for r in rows if r["accepted"]],
                  training_seconds=rows[-1]["elapsed"], elapsed=rows[-1]["elapsed"] + final_seconds,
                  match_seconds=match_seconds, checkpoint=checkpoint, published=False, smoke=cfg.smoke)
    save_json(result, logs / "summary.json")
    return result


def pipeline(cfg: Settings, run: str, root: Path = Path(".")) -> dict:
    import torch

    run_directory(root, run)
    logs = root / "runs" / run
    logs.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    champion = _initialize(logs, cfg)
    progress = logs / "progress.json"
    state = (_read(progress) if progress.exists() else
             dict(rows=[], current=0, good=0, window=[], good_window=[], snapshots=[], screens=[]))
    rows = state["rows"]
    _csv(logs, rows)
    if (logs / "summary.json").exists():
        return _read(logs / "summary.json")
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    _prune(logs, state)
    with worker_pool(cfg.workers) as pool:
        if "finalists" not in state:
            while len(rows) < cfg.generations and _budget(cfg, rows):
                _generation(pool, cfg, logs, champion, state)
                save_json(state, progress)
                _csv(logs, rows)
                _prune(logs, state)
            state["finalists"] = sorted(set([*state["snapshots"], state["current"]]))[-3:]
            save_json(state, progress)
        return _finish(pool, cfg, logs, champion, state)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    for key, default in asdict(Settings()).items():
        if key == "smoke":
            parser.add_argument("--smoke", action="store_true", help="CPU pipeline test, cannot pass")
        else:
            parser.add_argument("--" + key.replace("_", "-"), default=default, type=type(default))
    args = vars(parser.parse_args())
    run = args.pop("run")
    result = pipeline(Settings(**args), run)
    print(f"Finished {result['generations']}, selected={result['selected']}, "
          f"passed={result['confirmation']['passed']}", flush=True)


if __name__ == "__main__":
    main()
