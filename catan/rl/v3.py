"""Resumable distillation, PPO, candidate selection and independent reporting."""
import argparse
import csv
import hashlib
import json
import sys
from concurrent.futures import Executor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from .config import Config
from .evaluate import elo_delta, evaluate
from .imitation import generate, train_bc
from .search import SearchConfig
from .train import save, save_json, train, training_directory, worker_pool


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _measure(path: Path, report: Path, cfg: Config, pool: Executor, seed: int,
             search: SearchConfig | None = None, *, both: bool = False) -> dict:
    from .model import load_model

    settings = dict(checkpoint=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    seed=seed, search=asdict(search) if search else None)
    if report.exists():
        previous = _read(report)
        if (all(previous.get(k) == v for k, v in settings.items())
                and previous["heuristic_games"] == cfg.final_games
                and (not both or previous.get("random_games") == cfg.final_games)):
            print(f"Skipping completed {report.stem}", flush=True)
            return previous
    print(f"Evaluating {report.stem} seed={seed} games={cfg.final_games}", flush=True)
    scores = evaluate(load_model(path).cpu_weights(), cfg.final_games, seed, pool,
                      cfg.workers, search=search, heuristic_only=not both)
    result = {**settings, **scores}
    save_json(result, report)
    return result


def _finalize(cfg: Config, directory: Path, logs: Path, search: SearchConfig,
              teacher: Path | None) -> Path:
    import torch

    with (logs / "metrics.csv").open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["heuristic_rate"]]
    rows.sort(key=lambda r: (-float(r["heuristic_rate"]), int(r["update"])))
    paths = {f"ppo-{r['update']}": directory / f"candidate-{int(r['update']):08d}.pt"
             for r in rows[:3]}
    if not paths:
        raise ValueError("No PPO evaluations available")
    paths["bc"] = directory / "bc.pt"
    if teacher:
        paths["teacher"] = teacher

    selection = {}
    confirmation_seed = cfg.final_seed + cfg.final_games
    with worker_pool(cfg.workers) as pool:
        for name, path in paths.items():
            for mode, planner in (("raw", None), ("search", search)):
                key = f"{name}-{mode}"
                selection[key] = _measure(path, logs / f"select-{key}.json", cfg,
                                          pool, cfg.final_seed, planner)

        def rank(key: str) -> tuple[float, bool]:
            return selection[key]["heuristic_rate"], key.endswith("-raw")

        # Freeze the decision before looking at the reporting games.
        winner = max(selection, key=rank)
        trained = max((k for k in selection if k.startswith("ppo-") and k.endswith("-raw")),
                      key=rank)
        searched = max((k for k in selection if k.endswith("-search")), key=rank)
        save_json(dict(winner=winner, trained=trained, searched=searched,
                       selection=selection), logs / "selection.json")
        trained_search = trained.removesuffix("-raw") + "-search"
        control = searched.removesuffix("-search") + "-raw"
        required = ["bc-raw", trained, trained_search, searched, control, winner]
        reports = {}
        for key in dict.fromkeys(required):
            name, mode = key.rsplit("-", 1)
            report = logs / ("bc-eval.json" if key == "bc-raw" else f"confirm-{key}.json")
            reports[key] = _measure(paths[name], report, cfg, pool, confirmation_seed,
                                    search if mode == "search" else None, both=key == "bc-raw")

    raw = reports[control]
    chosen = reports[winner]
    summary = dict(winner=winner, games=cfg.final_games, seed=confirmation_seed,
                   bc=reports["bc-raw"], trained=reports[trained],
                   trained_search=reports[trained_search],
                   best_search=reports[searched], search_control=raw,
                   elo_delta=elo_delta(reports[searched]["heuristic_rate"], raw["heuristic_rate"]),
                   deployed=chosen, selection=selection)
    target = directory / "best.pt"
    record = directory / "best.json"
    if not (target.exists() and record.exists() and _read(record) == summary):
        source = paths[winner.rsplit("-", 1)[0]]
        data = torch.load(source, map_location="cpu", weights_only=True)
        save(dict(model=data["model"], hidden=data["hidden"], arch=data.get("arch", {}),
                  update=data.get("update", 0), search=chosen["search"], metrics=chosen), target)
        save_json(summary, record)
    save_json(summary, logs / "summary.json")
    print(f"Winner {winner} confirmation={chosen['heuristic_rate']:.2%} "
          f"games={cfg.final_games} seed={confirmation_seed}", flush=True)
    return target


def pipeline(cfg: Config, run: str, root: Path = Path(".")) -> Path:
    import torch
    directory = training_directory(root, run, cfg)
    logs = root / "runs" / run
    logs.mkdir(parents=True, exist_ok=True)
    if not cfg.final_games or cfg.init_checkpoint != "checkpoints/{run}/bc.pt":
        raise ValueError("Set final_games and initialize from this run's bc.pt")
    search = SearchConfig(**(cfg.search or {}))
    bc = cfg.imitation
    teacher = root / bc.teacher if bc.teacher else None
    spec = asdict(cfg)
    if teacher:
        spec["teacher_sha256"] = hashlib.sha256(teacher.read_bytes()).hexdigest()
    manifest = logs / "v3.json"
    if manifest.exists():
        if _read(manifest) != spec:
            raise ValueError("Configuration or teacher changed. Choose a fresh run.")
        if (logs / "summary.json").exists() and (directory / "best.pt").exists() and (
                directory / "best.json").exists():
            print("Skipping completed v3 pipeline", flush=True)
            return directory / "best.pt"
    elif directory.exists() and any(directory.glob("*.pt")):
        raise FileExistsError("Existing checkpoints. Choose a fresh v3 run.")
    else:
        save_json(spec, manifest)
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check the training environment before generation.")
    data = root / "data" / "imitation" / run
    if not (directory / "bc.pt").exists():
        generate(bc.games, cfg.workers, data, seed=cfg.seed, shard_games=bc.shard_games,
                 jitter_prob=bc.jitter_prob, validation_fraction=bc.validation_fraction,
                 choices_only=bc.choices_only)
        train_bc(cfg, run, data, root)
    else:
        print("Skipping generation and completed BC", flush=True)
    train(cfg, run, resume=True, root=root)
    return _finalize(cfg, directory, logs, search, teacher)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--config", default="configs/v3.yaml", type=Path)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    if args.log:
        sys.stdout = sys.stderr = args.log.open("a", buffering=1, encoding="utf-8")
    start = perf_counter()
    pipeline(Config.read(args.config), args.run)
    print(f"Pipeline complete in {perf_counter() - start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
