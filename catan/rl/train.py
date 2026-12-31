"""Train a four-seat policy from complete parallel self-play games."""
import argparse
import csv
import json
import multiprocessing as mp
import os
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from random import Random
from time import perf_counter, sleep

import numpy as np

from .config import Config
from .evaluate import evaluate
from .opponents import HEURISTIC
from .rollout import collect

COLUMNS = ["update", "games", "decisions", "wins", "learner_seats", "draws", "bonus",
           "loss", "value_loss", "entropy", "seconds"] + [
    f"{bot}_{field}" for bot in ("random", "heuristic")
    for field in ("games", "rate", "low", "high", "bot")
] + ["lr", "bc_kl_coef", "bc_kl"]


def worker_pool(workers: int) -> ProcessPoolExecutor:
    # Read on import by each spawned worker's BLAS runtime.
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    return ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))


def swap(tmp: Path, path: Path) -> None:
    """Put ``tmp`` in place of ``path``. On Windows another program reading either file blocks that for a moment."""
    for delay in (.05, .1, .2, .4, .8, 1.6, 3.2):
        try:
            return os.replace(tmp, path)
        except PermissionError:
            sleep(delay)
    os.replace(tmp, path)


def save(data: dict, path: Path) -> None:
    import torch
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    swap(tmp, path)


def save_json(data: dict, path: Path) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    swap(tmp, path)


def write_best_record(checkpoint: dict, directory: Path) -> None:
    save_json({key: checkpoint[key] for key in ("best_update", "best_score", "metrics")},
              directory / "best.json")


def snapshot_name(step: int) -> str:
    return f"policy-{step:08d}.pt"


def run_directory(root: Path, run: str) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", run):
        raise ValueError("Expected a simple run name")
    return root / "checkpoints" / run


def training_directory(root: Path, run: str, cfg: Config) -> Path:
    # Keep small smoke winners outside the server's newest-best scan.
    path = run_directory(root, run)
    return path if cfg.publish else root / "runs" / run / "checkpoints"


def repair_csv(path: Path, last: dict) -> None:
    """Reconcile incomplete CSV appends with the authoritative checkpoint."""
    rows = []
    if path.exists() and last:
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if (row["update"] or "").isdigit() and int(row["update"]) < last["update"]:
                    rows.append(row)
    if last:
        rows.append(last)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    swap(tmp, path)


def train(cfg: Config, run: str, resume: bool = False, root: Path = Path(".")) -> Path:
    # Keep torch imports in the learner. Windows spawn reimports this module.
    import torch
    from .model import PolicyValue, load_model
    from .ppo import update

    directory = training_directory(root, run, cfg)
    metrics = root / "runs" / run / "metrics.csv"
    directory.mkdir(parents=True, exist_ok=True)
    metrics.parent.mkdir(parents=True, exist_ok=True)
    latest = directory / "latest.pt"
    best = directory / "best.pt"
    previous = torch.load(latest, map_location="cpu", weights_only=True) if latest.exists() else None
    if previous and previous.get("stage") == "bc" and cfg.init_checkpoint:
        # BC publishes an inference checkpoint at update zero. PPO starts fresh Adam state.
        previous = None
    if previous and not resume:
        raise FileExistsError(f"{latest} exists, pass --resume or choose another run")

    device = cfg.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1 if cfg.hidden < 128 else 3)
    torch.manual_seed(cfg.seed)
    model = PolicyValue(cfg.hidden, cfg.blocks).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    last = {}
    league = {}
    best_score = best_update = None
    interrupted_save = False
    previous_league = set()
    # An interrupted update may have published best.pt before latest.pt.
    if resume and best.exists() and not cfg.final_games:
        data = torch.load(best, map_location="cpu", weights_only=True)
        best_score, best_update = data["best_score"], data["best_update"]
        write_best_record(data, directory)
        last_update = previous["update"] if previous else 0
        if data["update"] == last_update + 1:
            # The winning checkpoint includes the completed optimizer step and
            # league. Replaying it could overwrite the winning numbered policy.
            previous_league = set(previous["league"]) if previous else set()
            previous = data
            interrupted_save = True
    if previous:
        data = previous
        # Older v1 checkpoints predate the optional warm-start settings.
        settings = {**asdict(Config()), **data["config"]}
        settings["imitation"] = {**asdict(Config().imitation), **settings["imitation"]}
        for key, value in asdict(cfg).items():
            if key not in ("updates", "device", "eval_every", "eval_games") and settings[key] != value:
                raise ValueError(f"Incompatible checkpoint setting: {key}")
        model.load_state_dict(data["model"])
        optimizer.load_state_dict(data["optimizer"])
        last = data["metrics"]
        if cfg.final_games:
            best_score, best_update = data["best_score"], data["best_update"]
        league = {name: load_model(directory / name).cpu_weights() for name in data["league"]}
        if interrupted_save:
            save(data, latest)
            for name in previous_league.difference(league):
                if re.fullmatch(r"policy-[0-9]{8}\.pt", name) and name != snapshot_name(best_update):
                    (directory / name).unlink(missing_ok=True)
            print(f"Recovered update={best_update} from {best}", flush=True)
    start = last.get("update", 0) + 1
    repair_csv(metrics, last)
    elapsed = float(previous.get("elapsed", 0.)) if previous else 0.

    def budget_used(completed: int) -> bool:
        return bool(cfg.ppo_hours and elapsed >= 3600 * cfg.ppo_hours and
                    (not cfg.final_games or completed >= 3 * cfg.eval_every))

    if start > cfg.updates or budget_used(start - 1):
        print(f"Skipping completed PPO run={run} updates={start - 1}", flush=True)
        return latest
    teacher = None
    if cfg.init_checkpoint and (not previous or cfg.kl_weight(start)):
        source = root / cfg.init_checkpoint.replace("{run}", run)
        if not cfg.publish and cfg.init_checkpoint == "checkpoints/{run}/bc.pt":
            source = directory / "bc.pt"
        teacher = load_model(source, device).requires_grad_(False)
        if teacher.hidden != cfg.hidden:
            raise ValueError(f"Checkpoint hidden={teacher.hidden}, expected {cfg.hidden}")
        if not previous:
            model.load_state_dict(teacher.state_dict())
            print(f"Warm-started PPO from {source}", flush=True)
    print(f"run={run} device={device} workers={cfg.workers} start={start} updates={cfg.updates}",
          flush=True)
    if HEURISTIC is None:
        print("HeuristicBot unavailable, substituting current policy in training", flush=True)
    games = cfg.workers * cfg.games_per_worker
    with worker_pool(cfg.workers) as pool:
        for step in range(start, cfg.updates + 1):
            t0 = perf_counter()
            # Independent update seeds reproduce the schedule after a restart.
            rng = Random(cfg.seed + step)
            torch.manual_seed(rng.getrandbits(63))
            weights = model.cpu_weights()
            bonus = cfg.bonus(step)
            opponents = list(league.values())
            jobs = [pool.submit(collect, cfg, rng.getrandbits(62), weights,
                                rng.choice(opponents) if opponents else None, bonus)
                    for _ in range(cfg.workers)]
            batches, wins, seats, draws = zip(*(job.result() for job in jobs))
            batch = tuple(torch.from_numpy(np.concatenate(field)).to(device)
                          for field in zip(*batches))
            del jobs, batches
            row = dict(update=step, games=games, decisions=len(batch[0]), wins=sum(wins),
                       learner_seats=sum(seats), draws=sum(draws), bonus=bonus)
            row["lr"] = cfg.learning_rate(step)
            for group in optimizer.param_groups:
                group["lr"] = row["lr"]
            row.update(update(model, optimizer, cfg, batch, teacher, step))
            del batch
            improved = False
            if cfg.eval_every and step % cfg.eval_every == 0:
                row.update(evaluate(model.cpu_weights(), cfg.eval_games, 1000000000, pool, cfg.workers))
                # A skipped heuristic matchup ranks below any measured win rate.
                score = (row.get("heuristic_rate", -1.0), row["random_rate"])
                if best_score is None or score > best_score:
                    best_score, best_update = score, step
                    improved = True
            row["seconds"] = round(perf_counter() - t0, 3)
            snapshot = {"model": model.state_dict(), "hidden": cfg.hidden,
                        "arch": model.arch, "update": step}
            if cfg.final_games and "heuristic_rate" in row:
                # Independent of the rotating league and never served as best.
                save(snapshot, directory / f"candidate-{step:08d}.pt")
            retired = None
            if step % cfg.snapshot_every == 0 or (improved and cfg.init_checkpoint):
                name = snapshot_name(step)
                save(snapshot, directory / name)
                league[name] = model.cpu_weights()
                if len(league) > cfg.pool_size:
                    protected = snapshot_name(best_update) if best_update is not None else None
                    retired = next(key for key in league if key != protected)
                    del league[retired]
            checkpoint = dict(snapshot, config=asdict(cfg), optimizer=optimizer.state_dict(),
                              league=list(league), metrics=row,
                              best_score=best_score, best_update=best_update)
            elapsed += perf_counter() - t0
            checkpoint["elapsed"] = elapsed
            if improved and not cfg.final_games:
                save(checkpoint, best)
                write_best_record(checkpoint, directory)
                print(f"New best saved to {best} update={step} score={best_score}", flush=True)
            save(checkpoint, latest)
            if retired:
                (directory / retired).unlink(missing_ok=True)
            with metrics.open("a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=COLUMNS).writerow(row)
            print(f"update={step} games={games} decisions={row['decisions']} "
                  f"wins={sum(wins)}/{sum(seats)} draws={sum(draws)} "
                  f"loss={row['loss']:.5f} entropy={row['entropy']:.4f} "
                  f"bonus={bonus:.4f} lr={row['lr']:.3g} kl={row['bc_kl']:.5f} "
                  f"kl_coef={row['bc_kl_coef']:.4f} seconds={row['seconds']}", flush=True)
            if budget_used(step):
                print(f"PPO time budget reached after {step} updates", flush=True)
                break
    return latest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/full.yaml"))
    parser.add_argument("--run", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    if args.log:
        import sys
        sys.stdout = sys.stderr = args.log.open("a", buffering=1, encoding="utf-8")
    train(Config.read(args.config), args.run, args.resume)


if __name__ == "__main__":
    main()

