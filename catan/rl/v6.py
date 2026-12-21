"""Expert iteration with a rolling replay buffer and a matched serving gate."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import Executor
from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path
from time import perf_counter

from catan.bots import STYLES
from .evaluate import wilson
from .league import Player, export, match
from .search import SearchConfig
from .train import run_directory, save, save_json, worker_pool
from .v6_play import generate

COLUMNS = "generation champion pre_wins skipped raw_rate wins accepted elapsed".split()
STRIDE = 1_000_000
TRAIN, GATE, STYLES_SEED = 620_000_000_000, 640_000_000_000, 660_000_000_000


@dataclass(frozen=True)
class Settings:
    champion: str = "v3a-search2"
    search: str = "champion"
    fraction: float = .25
    temperature: float = .045
    replay: int = 3
    width: int | None = None
    blocks: int | None = None
    workers: int = 28
    device: str = "cuda"
    hours: float = 20.
    generations: int = 9999
    games: int = 1120
    gate_games: int = 2400
    style_games: int = 400
    epochs: int = 1
    batch: int = 1024
    lr: float = .00003

    def __post_init__(self) -> None:
        if not (0 < self.generations < 10000 and 0 < self.games <= STRIDE
                and min(self.workers, self.epochs, self.batch, self.replay) > 0
                and all(isfinite(v) and v > 0 for v in (self.hours, self.lr, self.temperature))
                and 0 <= self.fraction <= 1 and self.device in ("cpu", "cuda")
                and self.search in ("champion", "draft", "forecast", "tree")):
            raise ValueError("Invalid v6 settings")
        for games in (self.gate_games, self.style_games):
            if not 4 <= games <= STRIDE or games % 4:
                raise ValueError("Use complete four-seat rotations")


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def teacher_config(name: str, serving: SearchConfig) -> SearchConfig:
    if name == "tree":
        return SearchConfig(worlds=4, simulations=6)
    if name != "champion":
        return SearchConfig(draft=True, forecast=name == "forecast", samples=5)
    if not serving.worlds and (not serving.draft or serving.routes or serving.economy
                               or serving.connect):
        raise ValueError("Unsupported teacher, specify --search draft, forecast or tree")
    return serving


def _initialize(cfg: Settings, root: Path, logs: Path) -> Player:
    import torch
    from .model import load_model
    from .v6_train import warm_start

    source = run_directory(root, cfg.champion) / "best.pt"
    spec = dict(config=asdict(cfg), sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    manifest = logs / "v6.json"
    if manifest.exists():
        if _read(manifest) != spec:
            raise ValueError("Settings or champion changed. Use a new run.")
    elif any(p.name not in ("train.log", "v6.json.tmp") for p in logs.iterdir()):
        raise FileExistsError(logs)
    else:
        save_json(spec, manifest)
    champion = export(source, logs / "champion.npz")
    if champion.search is None:
        raise ValueError("Champion must include a search configuration")
    teacher_config(cfg.search, champion.search)
    initial = logs / "initial.pt"
    if not initial.exists():
        torch.manual_seed(TRAIN)
        model = warm_start(load_model(source), cfg.width, cfg.blocks)
        save(dict(model=model.state_dict(), arch=model.arch, hidden=model.hidden,
                  search=asdict(champion.search), update=0), initial)
    return champion


def gate(pool: Executor, cfg: Settings, candidate: Player, champion: Player, n: int) -> dict:
    players = dict(candidate=candidate, champion=champion)
    report = match(pool, cfg.workers, players, ["candidate"] + ["champion"] * 3,
                   cfg.gate_games, GATE + n * STRIDE)
    players.update({name: Player(style=name) for name in STYLES})
    styles = match(pool, cfg.workers, players, ["candidate", *STYLES], cfg.style_games,
                   STYLES_SEED + n * STRIDE, mixed=True)
    wins = report["table"]["candidate"]["wins"]
    return dict(gate=report, styles=styles, wins=wins,
                accepted=wilson(wins, cfg.gate_games)[0] > .25)


def _csv(logs: Path, rows: list[dict]) -> None:
    tmp = logs / "generations.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(logs / "generations.csv")


def _expire(logs: Path, oldest: int) -> None:
    folder = logs / str(oldest) / "replay"
    if folder.exists():
        for path in folder.glob("*.npz"):
            path.unlink()
        folder.rmdir()


def pipeline(cfg: Settings, run: str, root: Path = Path(".")) -> dict:
    import torch
    from .v6_train import replay_paths, train

    run_directory(root, run)
    logs = root / "runs" / run
    logs.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    champion = _initialize(cfg, root, logs)
    teacher = teacher_config(cfg.search, champion.search)
    progress = logs / "progress.json"
    rows = _read(progress)["rows"] if progress.exists() else []
    _csv(logs, rows)
    summary = logs / "summary.json"
    if summary.exists():
        return _read(summary)
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    accepted = [row["generation"] for row in rows if row["accepted"]]
    elapsed = rows[-1]["elapsed"] if rows else 0.
    if accepted:
        champion = Player(logs / str(accepted[-1]) / "candidate.npz", champion.search)
    if len(rows) > cfg.replay:
        _expire(logs, len(rows) - cfg.replay)
    with worker_pool(cfg.workers) as pool:
        for n in range(len(rows) + 1, cfg.generations + 1):
            if rows and elapsed + max(r["seconds"] for r in rows[-3:]) >= cfg.hours * 3600:
                break
            start = perf_counter()
            folder = logs / str(n)
            folder.mkdir(exist_ok=True)
            incumbent = accepted[-1] if accepted else cfg.champion
            print(f"Generation {n}, champion={incumbent}, elapsed={elapsed:.1f}s", flush=True)
            seed = TRAIN + n * STRIDE
            play = generate(pool, folder / "replay", replace(champion, search=teacher), seed,
                            cfg.games, cfg.fraction, cfg.temperature, cfg.workers)
            print(json.dumps(play), flush=True)
            source = logs / str(n - 1) / "candidate.pt" if n > 1 else logs / "initial.pt"
            path = folder / "candidate.pt"
            stats = train(source, path, replay_paths(logs, n, cfg.replay), n, seed,
                          cfg.device, cfg.epochs, cfg.batch, cfg.lr)
            print(json.dumps(stats), flush=True)
            candidate = export(path, path.with_suffix(".npz"))
            result = gate(pool, cfg, candidate, champion, n)
            seconds = perf_counter() - start
            elapsed += seconds
            rows.append(dict(generation=n, champion=incumbent, skipped=False, elapsed=elapsed,
                             seconds=seconds, training={**play, **stats}, **result))
            # Only this atomic write commits a generation. A partial one is replayed.
            save_json(dict(rows=rows), progress)
            _csv(logs, rows)
            if result["accepted"]:
                champion = candidate
                accepted.append(n)
            if n > cfg.replay:
                _expire(logs, n - cfg.replay)
            print(f"Generation {n} accepted={result['accepted']}", flush=True)

    if accepted:
        data = torch.load(logs / str(accepted[-1]) / "candidate.pt",
                          map_location="cpu", weights_only=True)
        save({k: data[k] for k in ("model", "arch", "hidden", "search", "update")}, logs / "best.pt")
    result = dict(generations=len(rows), accepted=accepted, training_seconds=elapsed,
                  selected=accepted[-1] if accepted else None, published=False,
                  checkpoint="best.pt" if accepted else None, rows=rows)
    save_json(result, summary)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    descriptions = dict(
        champion="Source name under checkpoints/ (must contain best.pt)",
        search="Self-play teacher: champion, forecast, draft or tree",
        fraction="Search probability outside setup and robber phases",
        temperature="Softmax temperature for rollout and draft scores",
        replay="Generations in the replay window, including the current one",
        width="Residual width, at least the source width",
        blocks="Residual depth, at least the source block count",
    )
    for key, default in asdict(Settings()).items():
        parser.add_argument("--" + key.replace("_", "-"), default=default,
                            type=int if default is None else type(default), help=descriptions.get(key))
    args = vars(parser.parse_args())
    run = args.pop("run")
    result = pipeline(Settings(**args), run)
    print(f"Completed {result['generations']} generations, selected={result['selected']}")


if __name__ == "__main__":
    main()
