"""Record heuristic trajectories and train the shared policy and value heads."""
from __future__ import annotations

import argparse
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
from random import Random
from time import perf_counter
from typing import TYPE_CHECKING, Iterator

import numpy as np

from catan.bots import HeuristicBot, HeuristicWeights
from catan.engine import Game
from .config import Config, ImitationConfig
from .encode import TO_ENGINE, encode
from .evaluate import evaluate
from .train import run_directory, save, save_json, training_directory, worker_pool

if TYPE_CHECKING:
    import torch
    from .model import PolicyValue

FROM_ENGINE = TO_ENGINE.argsort(axis=1)


def _jitter(rng: Random) -> HeuristicBot:
    w = HeuristicWeights()

    def vary(value: float) -> float:
        return value * rng.uniform(0.8, 1.2)

    return HeuristicBot(replace(w, resource_value=tuple(map(vary, w.resource_value)),
                                diversity=vary(w.diversity), scarcity=vary(w.scarcity),
                                generic_port=vary(w.generic_port), specific_port=vary(w.specific_port),
                                road_discount=vary(w.road_discount), leader=vary(w.leader),
                                steal=vary(w.steal)))


def _write_shard(path: Path, seeds: range, jitter_prob: float, choices_only: bool = False) -> int:
    observations, masks, actions, outcomes, seats = [], [], [], [], []
    offsets = [0]
    jittered = []
    default = HeuristicBot()
    for seed in seeds:
        game = Game.new(4, seed=seed)
        rng = Random(seed ^ 0xBCA1)
        jittered.append(rng.random() < jitter_prob)
        bots = [_jitter(rng) for _ in range(4)] if jittered[-1] else [default] * 4
        while not game.is_over:
            p = game.current_player
            moves = game.legal_actions()
            if choices_only and len(moves) == 1:
                game.step(moves[0])
                continue
            view = game.state.public_view(p)
            action = moves[0] if len(moves) == 1 else bots[p].choose(view, moves)
            observations.append(encode(view).flat())
            masks.append(game.legal_mask()[TO_ENGINE[p]])
            actions.append(FROM_ENGINE[p, action])
            seats.append(p)
            game.step(action)
        outcomes.extend(p == game.winner for p in seats[offsets[-1]:])
        offsets.append(len(actions))
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, obs=np.stack(observations), mask=np.stack(masks),
                            action=np.asarray(actions, np.int64), outcome=np.asarray(outcomes, np.float32),
                            seat=np.asarray(seats, np.uint8), offsets=np.asarray(offsets),
                            seeds=np.asarray(seeds), jittered=np.asarray(jittered))
    tmp.replace(path)
    return len(actions)


def generate(games: int = 200000, workers: int = 28, out: Path = Path("data/imitation"),
             *, seed: int = 42, shard_games: int = 32, jitter_prob: float = 0.2,
             validation_fraction: float = 0.02, choices_only: bool = False) -> None:
    """Allocate whole games to validation before jitter or sharding. Resume by shard."""
    if min(games, workers, shard_games) < 1 or not 0 <= jitter_prob <= 1 or not 0 < validation_fraction < 1:
        raise ValueError("Invalid generation parameters")
    val = min(games - 1, max(1, round(games * validation_fraction)))
    spec = dict(version=1, games=games, seed=seed, shard_games=shard_games,
                validation_games=val, jitter_prob=jitter_prob)
    if choices_only:
        spec["choices_only"] = True
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "dataset.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != spec:
            raise ValueError(f"Incompatible generation settings in {out}")
    elif any(out.glob("*.npz")):
        raise ValueError(f"Unrecognized dataset in {out}")
    else:
        save_json(spec, manifest)
    pending = []
    for split, start, stop, prob in (("val", 0, val, 0.), ("train", val, games, jitter_prob)):
        for first in range(start, stop, shard_games):
            path = out / f"{split}-{first:08d}.npz"
            if not path.exists():
                pending.append((path, range(seed + first, seed + min(first + shard_games, stop)), prob))
    if not pending:
        print(f"Skipping generation, {games} games already recorded", flush=True)
        return
    t0 = perf_counter()
    count = 0
    with worker_pool(min(workers, len(pending))) as pool:
        tasks = [pool.submit(_write_shard, *job, choices_only) for job in pending]
        for n, future in enumerate(as_completed(tasks), 1):
            count += future.result()
            if n % 50 == 0 or n == len(tasks):
                print(f"generation shards={n}/{len(tasks)} decisions={count} "
                      f"decisions/sec={count / (perf_counter() - t0):.1f}", flush=True)


def _read_shard(path: Path) -> tuple[np.ndarray, ...]:
    with np.load(path, allow_pickle=False) as data:
        return tuple(data[key] for key in ("obs", "mask", "action", "outcome"))


def _prefetch(paths: list[Path], depth: int = 1) -> Iterator[tuple[np.ndarray, ...]]:
    """Overlap decompression with training without queueing a whole epoch in RAM."""
    with ThreadPoolExecutor(max_workers=depth) as pool:
        pending = deque(pool.submit(_read_shard, path) for path in paths[:depth])
        for path in paths[depth:]:
            shard = pending.popleft().result()
            pending.append(pool.submit(_read_shard, path))
            yield shard
        for future in pending:
            yield future.result()


def _epoch(model: PolicyValue, paths: list[Path], cfg: Config, seed: int,
           optimizer: torch.optim.Optimizer | None = None,
           teacher: PolicyValue | None = None) -> dict[str, float]:
    import torch
    import torch.nn.functional as F
    from .ppo import masked_kl

    training = optimizer is not None
    model.train(training)
    device = next(model.parameters()).device
    totals = torch.zeros(7, device=device, dtype=torch.float64)
    order = paths.copy()
    if training:
        Random(seed).shuffle(order)
        torch.manual_seed(seed)
    with torch.set_grad_enabled(training):
        start = perf_counter()
        depth = 4 if device.type == "cuda" and cfg.imitation.choices_only else 1
        for number, shard in enumerate(_prefetch(order, depth), 1):
            x, mask, action, outcome = [torch.from_numpy(a).to(device) for a in shard]
            totals[5] += len(x)
            totals[6] += (outcome - 0.25).square().sum()
            indices = (torch.randperm if training else torch.arange)(len(x), device=device)
            for idx in indices.split(cfg.imitation.batch_size):
                legal, target = mask[idx], action[idx]
                inputs = x[idx]
                logits, value = model(inputs, legal)
                policy_loss = F.cross_entropy(logits, target)
                value_loss = F.mse_loss(value, outcome[idx])
                objective = policy_loss + cfg.value_coef * value_loss
                if teacher is not None:
                    with torch.no_grad():
                        ref, estimate = teacher(inputs, legal)
                    soft = masked_kl(logits, ref, legal) + cfg.value_coef * F.mse_loss(value, estimate)
                    objective = torch.lerp(objective, soft, cfg.imitation.distill)
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    objective.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                with torch.no_grad():
                    correct = logits.argmax(-1) == target
                    choice = legal.sum(-1) > 1
                    totals[:2] += torch.stack((policy_loss, value_loss)) * len(idx)
                    totals[2:5] += torch.stack((correct.sum(), (correct & choice).sum(), choice.sum()))
            if training and number % 500 == 0:
                rate = totals[5].item() / (perf_counter() - start)
                print(f"BC training shards={number}/{len(order)} decisions/sec={rate:.1f}", flush=True)
    ce, mse, correct, matched, choices, n, baseline = totals.tolist()
    return dict(loss=(ce + cfg.value_coef * mse) / n, ce=ce / n, value_loss=mse / n,
                baseline_mse=baseline / n, top1=correct / n, choice_top1=matched / max(1, choices))


def _fit(cfg: Config, data: Path, directory: Path, settings: dict, root: Path) -> dict:
    import torch
    from .model import PolicyValue, load_model

    bc = cfg.imitation
    train_files = sorted(data.glob("train-*.npz"))
    val_files = sorted(data.glob("val-*.npz"))
    if not train_files or not val_files:
        raise ValueError("BC requires at least two games and a validation split")
    device = cfg.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1 if cfg.hidden < 128 else 3)
    torch.manual_seed(cfg.seed)
    model = PolicyValue(cfg.hidden, cfg.blocks).to(device)
    teacher = (load_model(root / bc.teacher, device).requires_grad_(False)
               if bc.teacher and bc.distill else None)
    # The site layer directly scores normalized pips. Its coefficients need
    # much larger absolute changes than the deep policy's individual weights.
    optimizer = torch.optim.Adam([
        {"params": [p for name, p in model.named_parameters() if not name.startswith("site.")]},
        {"params": model.site.parameters(), "lr": bc.lr * 10},
    ], lr=bc.lr)
    progress = directory / "bc-progress.pt"
    best = None
    epoch = stale = 0
    if progress.exists():
        state = torch.load(progress, map_location="cpu", weights_only=True)
        if state["settings"] != settings:
            raise ValueError("Incompatible BC settings, choose a fresh run")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        epoch, stale, best = state["epoch"], state["stale"], state["best"]
    print(f"BC device={device} completed_epochs={epoch}", flush=True)
    while epoch < bc.epochs and stale < bc.patience:
        epoch += 1
        training = _epoch(model, train_files, cfg, cfg.seed + epoch, optimizer, teacher)
        validation = _epoch(model, val_files, cfg, cfg.seed)
        if best is None or validation["loss"] < best["validation"]["loss"]:
            best = dict(model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        hidden=cfg.hidden, arch=model.arch, update=0, stage="bc", epoch=epoch,
                        validation=validation, settings=settings, config=asdict(cfg))
            stale = 0
        else:
            stale += 1
        save(dict(settings=settings, epoch=epoch, stale=stale, best=best, arch=model.arch, hidden=cfg.hidden,
                  model=model.state_dict(), optimizer=optimizer.state_dict()), progress)
        print(f"BC epoch={epoch} train_loss={training['loss']:.5f} val_loss={validation['loss']:.5f} "
              f"val_value_mse={validation['value_loss']:.5f} baseline_mse={validation['baseline_mse']:.5f} "
              f"top1={validation['top1']:.2%} "
              f"choice_top1={validation['choice_top1']:.2%} stale={stale}", flush=True)
    assert best is not None
    return best


def train_bc(cfg: Config, run: str, data: Path, root: Path = Path(".")) -> Path:
    """Publish the best validation epoch, preserving any subsequent PPO progress."""
    import torch

    directory = training_directory(root, run, cfg)
    directory.mkdir(parents=True, exist_ok=True)
    target, latest = directory / "bc.pt", directory / "latest.pt"
    spec = json.loads((data / "dataset.json").read_text(encoding="utf-8"))
    for split, start, stop in (("val", 0, spec["validation_games"]),
                               ("train", spec["validation_games"], spec["games"])):
        expected = {f"{split}-{i:08d}.npz" for i in range(start, stop, spec["shard_games"])}
        if expected != {p.name for p in data.glob(f"{split}-*.npz")}:
            raise ValueError("Incomplete or unexpected shards, rerun generation")
    imitation = asdict(cfg.imitation)
    # Preserve the settings schema of existing v2 progress files.
    if not cfg.imitation.teacher and not cfg.imitation.choices_only:
        for key in ("teacher", "distill", "choices_only"):
            imitation.pop(key)
    settings = dict(dataset=spec, seed=cfg.seed, hidden=cfg.hidden, value_coef=cfg.value_coef,
                    imitation=imitation)
    if cfg.blocks:
        settings["blocks"] = cfg.blocks
    if target.exists():
        best = torch.load(target, map_location="cpu", weights_only=True)
        if best["settings"] != settings:
            raise ValueError("Incompatible BC settings, choose a fresh run")
        print("Skipping completed BC training", flush=True)
    else:
        if latest.exists():
            raise FileExistsError(f"{latest} already exists without bc.pt, choose a fresh run")
        best = _fit(cfg, data, directory, settings, root)
        save(best, target)
    if not latest.exists():
        save(best, latest)
    print(f"BC best epoch={best['epoch']} validation top1={best['validation']['top1']:.2%} "
          f"choice_top1={best['validation']['choice_top1']:.2%}", flush=True)
    return target


def evaluate_bc(cfg: Config, run: str, root: Path = Path(".")) -> None:
    from .model import load_model

    checkpoint = training_directory(root, run, cfg) / "bc.pt"
    report = root / "runs" / run / "bc-eval.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    if report.exists():
        metrics = json.loads(report.read_text(encoding="utf-8"))
        if metrics["heuristic_games"] == metrics["random_games"] == cfg.eval_games:
            print("Skipping completed BC evaluation", flush=True)
            return
    with worker_pool(cfg.workers) as pool:
        metrics = evaluate(load_model(checkpoint).cpu_weights(), cfg.eval_games,
                           1000000000, pool, cfg.workers)
    save_json(metrics, report)


def pipeline(cfg: Config, run: str, root: Path = Path(".")) -> Path:
    """Run generation, imitation, balanced evaluation and the existing PPO trainer."""
    from .train import train

    directory = run_directory(root, run)
    if not cfg.init_checkpoint or (
        root / cfg.init_checkpoint.replace("{run}", run)
    ).resolve() != (directory / "bc.pt").resolve():
        raise ValueError("Pipeline init_checkpoint must point to this run's bc.pt")
    if (directory / "latest.pt").exists() and not (directory / "bc.pt").exists():
        raise FileExistsError("Existing run without a BC checkpoint, choose a fresh run")
    data = root / "data" / "imitation" / run
    bc = cfg.imitation
    generate(bc.games, cfg.workers, data, seed=cfg.seed, shard_games=bc.shard_games,
             jitter_prob=bc.jitter_prob, validation_fraction=bc.validation_fraction,
             choices_only=bc.choices_only)
    train_bc(cfg, run, data, root)
    evaluate_bc(cfg, run, root)
    return train(cfg, run, resume=True, root=root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate")
    gen.add_argument("--games", type=int, default=ImitationConfig.games)
    gen.add_argument("--workers", type=int, default=Config.workers)
    gen.add_argument("--seed", type=int, default=Config.seed)
    gen.add_argument("--out", type=Path, default=Path("data/imitation"))
    gen.add_argument("--shard-games", type=int, default=ImitationConfig.shard_games)
    gen.add_argument("--jitter-prob", type=float, default=ImitationConfig.jitter_prob)
    gen.add_argument("--validation-fraction", type=float, default=ImitationConfig.validation_fraction)
    for cmd in ("train", "pipeline"):
        sub = commands.add_parser(cmd)
        sub.add_argument("--config", type=Path, default=Path("configs/v2.yaml"))
        sub.add_argument("--run", required=True)
        if cmd == "train":
            sub.add_argument("--data", type=Path, default=Path("data/imitation"))
        else:
            sub.add_argument("--log", type=Path)
    args = parser.parse_args()
    if args.command == "generate":
        del args.command
        generate(**vars(args))
    elif args.command == "train":
        cfg = Config.read(args.config)
        train_bc(cfg, args.run, args.data)
        evaluate_bc(cfg, args.run)
    else:
        if args.log:
            import sys
            sys.stdout = sys.stderr = args.log.open("a", buffering=1, encoding="utf-8")
        pipeline(Config.read(args.config), args.run)
        print("Pipeline complete", flush=True)


if __name__ == "__main__":
    main()
