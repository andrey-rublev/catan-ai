"""Trade-aware self-play, resumable from the last completed training or evaluation stage."""
import argparse
import hashlib
import json
from concurrent.futures import Executor
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

from catan.bots import STYLES
from .evaluate import wilson
from .league import Player, export, match
from .serving import SEARCH2
from .train import run_directory, save, save_json, worker_pool
from .v5_train import Mix, train_generation

STRIDE = 1_000_000
TRAIN = 500_000_000_000
GATE = 520_000_000_000
CONFIRM = 540_000_000_000


@dataclass(frozen=True)
class Settings:
    workers: int = 28
    device: str = "cuda"
    hours: float = 20
    generations: int = 9999
    games: int = 1120
    gate_games: int = 2400
    style_games: int = 400
    epochs: int = 3
    batch: int = 512
    lr: float = .0001
    mix: Mix = Mix()

    def __post_init__(self) -> None:
        if not (0 < self.generations < 10000 and 0 < self.games <= STRIDE
                and min(self.workers, self.hours, self.epochs, self.batch, self.lr) > 0
                and self.device in ("cpu", "cuda")):
            raise ValueError("Invalid training settings")
        for games in (self.gate_games, self.style_games):
            if not 4 <= games <= STRIDE or games % 4:
                raise ValueError("Use complete four-seat rotations")


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def passed(report: dict) -> bool:
    games = report["games"]
    row = report["table"]["candidate"]
    return (report["player_trades"] and report["field"] == ["candidate"] + ["champion"] * 3
            and games >= 4 and games % 4 == 0 and row["seats"] == games
            and 0 <= row["wins"] <= games and wilson(row["wins"], games)[0] > .25)


def evaluate_candidate(pool: Executor, workers: int, candidate: Player, champion: Player,
                       games: int, style_games: int, seed: int, folder: Path) -> dict:
    """Draws count as non-wins. The styles row is diagnostic only."""
    players = dict(candidate=candidate, champion=champion)
    players.update({name: Player(style=name) for name in STYLES})
    reports = {}
    for label, rivals, count in (("gate", ["champion"] * 3, games),
                                 ("styles", list(STYLES), style_games)):
        path = folder / f"{label}.json"
        if not path.exists():
            result = match(pool, workers, players, ["candidate", *rivals], count, seed,
                           mixed=label == "styles", player_trades=True, profile=True)
            save_json(result, path)
        reports[label] = _read(path)
    return dict(**reports, accepted=passed(reports["gate"]))


def _initialize(root: Path, logs: Path, cfg: Settings) -> tuple[Player, Player]:
    import torch
    from .model import load_model, warm_start_v5

    sources = {name: root / "checkpoints" / name / "best.pt"
               for name in ("v3a-plus", "v3a-search2")}
    spec = dict(config=asdict(cfg), hashes={name: hashlib.sha256(path.read_bytes()).hexdigest()
                                         for name, path in sources.items()})
    manifest = logs / "v5.json"
    if manifest.exists():
        if _read(manifest) != spec:
            raise ValueError("Settings or source checkpoints changed. Use a fresh run.")
    elif any(p.name not in ("train.log", "pipeline.lock", "v5.json.tmp") for p in logs.iterdir()):
        raise FileExistsError(logs)
    else:
        save_json(spec, manifest)
    plus, hard = [export(path, logs / f"{name}.npz") for name, path in sources.items()]
    if hard.search != SEARCH2["forecast"]:
        raise ValueError("Expected v3a-search2 with the forecast preset")
    path = logs / "initial.pt"
    if not path.exists():
        torch.manual_seed(TRAIN)
        model = warm_start_v5(load_model(sources["v3a-plus"]))
        save(dict(model=model.state_dict(), hidden=model.hidden, arch=model.arch,
                  update=0, search=asdict(hard.search)), path)
    return plus, hard


def pipeline(cfg: Settings, run: str, root: Path = Path(".")) -> dict:
    import torch

    run_directory(root, run)  # Validate a simple name without creating a published checkpoint.
    logs = root / "runs" / run
    logs.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    plus, hard = _initialize(root, logs, cfg)
    summary = logs / "summary.json"
    if summary.exists():
        return _read(summary)
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    progress = logs / "progress.json"
    rows = _read(progress)["rows"] if progress.exists() else []
    accepted = [row["generation"] for row in rows if row["accepted"]]
    champions = [plus, hard] + [Player(logs / str(n) / "candidate.npz", hard.search)
                                for n in accepted]
    elapsed = sum(r["seconds"] for r in rows)
    with worker_pool(cfg.workers) as pool:
        for n in range(len(rows) + 1, cfg.generations + 1):
            folder = logs / str(n)
            # Reserve a fresh confirmation against Hard if a challenger wins.
            if rows and not folder.exists():
                estimate = max(r["seconds"] for r in rows[-3:])
                if elapsed + 2 * estimate >= cfg.hours * 3600:
                    break
            folder.mkdir(exist_ok=True)
            start = perf_counter()
            print(f"Generation {n}, elapsed {elapsed:.1f}s", flush=True)
            source = logs / str(n - 1) / "candidate.pt" if n > 1 else logs / "initial.pt"
            path = folder / "candidate.pt"
            reused = 0.
            if not path.exists():
                learner = export(source, source.with_suffix(".npz"))
                stats = train_generation(pool, cfg.workers, source, learner, champions[-9:],
                                         cfg.mix, TRAIN + n * STRIDE, cfg.games, path,
                                         cfg.device, n, cfg.epochs, cfg.batch, cfg.lr)
            else:
                stats = torch.load(path, map_location="cpu", weights_only=True)["training"]
                reused = stats["play_seconds"] + stats["train_seconds"]
            print(json.dumps(stats), flush=True)
            candidate = export(path, path.with_suffix(".npz"))
            for stage in ("gate.json", "styles.json"):
                if (folder / stage).exists():
                    reused += _read(folder / stage)["seconds"]
            result = evaluate_candidate(pool, cfg.workers, candidate, champions[-1],
                                        cfg.gate_games, cfg.style_games, GATE + n * STRIDE, folder)
            seconds = perf_counter() - start + reused
            rows.append(dict(generation=n, champion=accepted[-1] if accepted else "v3a-search2",
                             training=stats, seconds=seconds, **result))
            elapsed += seconds
            if result["accepted"]:
                accepted.append(n)
                champions.append(candidate)
            save_json(dict(rows=rows, elapsed=elapsed), progress)
            print(f"Generation {n} accepted={result['accepted']}", flush=True)

        confirmation = None
        if accepted:
            folder = logs / "confirmation"
            folder.mkdir(exist_ok=True)
            confirmation = evaluate_candidate(pool, cfg.workers, champions[-1], hard,
                                              cfg.gate_games, cfg.style_games, CONFIRM, folder)
        winner = accepted[-1] if confirmation and confirmation["accepted"] else None
        result = dict(generations=len(rows), accepted=accepted, training_seconds=elapsed,
                      confirmation=confirmation, selected=winner, published=False,
                      checkpoint=f"{winner}/candidate.pt" if winner else None, rows=rows)
        save_json(result, summary)
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--mix", type=float, nargs=3, metavar=("CURRENT", "PAST", "STYLES"),
                        default=(.4, .2, .4))
    for key in ("workers", "hours", "generations", "games", "gate_games", "style_games",
                "device", "epochs", "batch", "lr"):
        default = getattr(Settings, key)
        parser.add_argument("--" + key.replace("_", "-"), default=default,
                            type=float if key == "hours" else type(default))
    args = vars(parser.parse_args())
    run = args.pop("run")
    args["mix"] = Mix(*args["mix"])
    result = pipeline(Settings(**args), run)
    print(f"Completed {result['generations']} generations, selected={result['selected']}")


if __name__ == "__main__":
    main()
