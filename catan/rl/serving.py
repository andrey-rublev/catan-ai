"""Audit a search preset against two fixed fields and optionally publish a winner."""
import argparse
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import numpy as np
import yaml

from catan.bots import HeuristicBot
from catan.engine import Game
from .league import Player, export, match
from .evaluate import wilson
from .search import SearchConfig
from .train import save, save_json, worker_pool


def _pin() -> None:
    """Pin this CLI process only, after all league workers have exited."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        process = wintypes.HANDLE(-1)
        allowed, system = ctypes.c_size_t(), ctypes.c_size_t()
        if not kernel.GetProcessAffinityMask(process, ctypes.byref(allowed), ctypes.byref(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        cpu = allowed.value & -allowed.value
        if not kernel.SetProcessAffinityMask(process, ctypes.c_size_t(cpu)):
            raise ctypes.WinError(ctypes.get_last_error())
    elif hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    else:
        raise RuntimeError("This platform does not support the one-core audit")


def load_bot(checkpoint: Path, *, trades: bool = True):
    """Load the same checkpoint adapter used by four-seat rooms."""
    from .agent import NeuralBot
    return NeuralBot(checkpoint, trades=trades)


def latency(checkpoint: Path, seed: int, games: int = 20) -> dict:
    from .trading import room_moves
    bot = load_bot(checkpoint)
    trades = bot.model.trades
    rival = HeuristicBot()
    timings = []
    for i in range(games):
        game = Game.new(seed=seed + i, player_trades=trades)
        while not game.is_over:
            moves = room_moves(game) if trades else game.legal_actions()
            if len(moves) == 1:
                action = moves[0]
            elif game.current_player == i % 4:
                start = perf_counter()
                action = bot.act(game, moves)
                timings.append(1000 * (perf_counter() - start))
            else:
                action = rival.act(game, moves)
            game.step(action)
    return dict(seed=seed, games=games, choices=len(timings), mean=float(np.mean(timings)),
                p95=float(np.percentile(timings, 95)), maximum=max(timings))


def pinned_latency(checkpoint: Path, seed: int) -> dict:
    """Call only in a process that will exit once timing finishes."""
    import torch
    torch.set_num_threads(1)
    _pin()
    return latency(checkpoint, seed)


def within_budget(timing: dict) -> bool:
    return timing["mean"] <= 150 and timing["p95"] <= 400 and timing["maximum"] <= 2000


SEARCH2 = {
    "economy": SearchConfig(draft=True, samples=5, economy=True),
    "adaptive": SearchConfig(draft=True, samples=5, adaptive=True),
    "connect": SearchConfig(draft=True, samples=5, connect=True),
    "forecast": SearchConfig(draft=True, samples=5, forecast=True),
}
SCREEN_SEED = 7_000_000_000


def qualifies_search2(report: dict) -> bool:
    """Recompute the gate from counts, retaining all draws in the denominator."""
    head, control = report["plus"], report["heuristic"]
    if head["seed"] != control["seed"] or head["seed"] < SCREEN_SEED + 1000:
        return False
    for name in ("plus", "heuristic"):
        field = report[name]
        row = field["table"]["candidate"]
        if (field["games"] != 2400 or row["seats"] != 2400 or not 0 <= row["wins"] <= 2400
                or field["field"] != ["candidate", name, name, name]):
            return False
    timing = report["latency_ms"]
    return (wilson(head["table"]["candidate"]["wins"], 2400)[0] > .25
            and control["table"]["candidate"]["wins"] >= 984
            and timing["choices"] > 0 and within_budget(timing))


def publish_search2(root: Path, report: dict) -> bool:
    """Stage and verify the checkpoint before making the whole directory visible."""
    import torch
    from .model import load_model
    if not qualifies_search2(report):
        return False
    checkpoints = root / "checkpoints"
    dest = checkpoints / "v3a-search2"
    if dest.exists():
        raise FileExistsError(dest)
    if SearchConfig(**report["search"]) != SEARCH2[report["variant"]]:
        raise ValueError("Search settings do not match the audited preset")
    source = checkpoints / "v3a/best.pt"
    for path, key in ((source, "sha256"), (checkpoints / "v3a-plus/best.pt", "plus_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != report[key]:
            raise ValueError(f"Checkpoint changed since audit: {path}")
    data = torch.load(source, map_location="cpu", weights_only=True)
    # A private TemporaryDirectory's ACL survives a Windows rename. Create a
    # normal sibling instead so both the directory and files inherit access.
    stage = checkpoints / f".v3a-search2-{uuid4().hex}"
    stage.mkdir()
    try:
        candidate = stage / "best.pending"
        save_json(report, stage / "best.json")
        save({**data, "search": report["search"], "metrics": report}, candidate)
        model = load_model(candidate)
        if model.search != SEARCH2[report["variant"]] or any(
                not torch.equal(data["model"][k], v) for k, v in model.state_dict().items()):
            raise ValueError("Candidate failed checkpoint round-trip")
        candidate.rename(stage / "best.pt")
        stage.rename(dest)
    except BaseException:
        rmtree(stage)
        raise
    return True


def audit_search2(variant: str, games: int, seed: int, workers: int) -> dict:
    import torch
    search = SEARCH2[variant]
    logs = Path("runs") / f"search2-{variant}-{seed}"
    logs.mkdir(parents=True, exist_ok=False)
    source = Path("checkpoints/v3a/best.pt")
    plus = Path("checkpoints/v3a-plus/best.pt")
    report = dict(variant=variant, search=asdict(search),
                  sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  plus_sha256=hashlib.sha256(plus.read_bytes()).hexdigest())
    with TemporaryDirectory() as folder:
        dest = Path(folder)
        data = torch.load(source, map_location="cpu", weights_only=True)
        candidate = dest / "candidate.pt"
        save({**data, "search": asdict(search)}, candidate)
        players = dict(candidate=export(candidate, dest / "candidate.npz"),
                       plus=export(plus, dest / "plus.npz"), heuristic=Player())
        if players["plus"].search != SearchConfig(draft=True, samples=5):
            raise ValueError("Expected the audited v3a-plus preset")
        with worker_pool(workers) as pool:
            for rival in ("plus", "heuristic"):
                report[rival] = match(pool, workers, players, ["candidate"] + [rival] * 3,
                                      games, seed)
                save_json(report, logs / f"{rival}.json")
        # Spawn after worker_pool sets BLAS variables, before NumPy is imported
        # in the timing process. Pin only this child, leaving the caller alone.
        with worker_pool(1) as pool:
            report["latency_ms"] = pool.submit(pinned_latency, candidate, seed + games).result()
    save_json(report, logs / "audit.json")
    print(json.dumps(report["latency_ms"]), flush=True)
    return report


def publish_plus(root: Path, report: dict) -> bool:
    """Only package the audited original weights, with the measured planner."""
    import torch
    from .v4 import passed
    source = root / "checkpoints/v3a/best.pt"
    if hashlib.sha256(source.read_bytes()).hexdigest() != report["sha256"]:
        raise ValueError("Expected the audited v3a weights")
    if (not within_budget(report["latency_ms"]) or not passed(report["v3a"])
            or any(report[k]["games"] < 1000 for k in ("v3a", "heuristic"))):
        return False
    data = torch.load(source, map_location="cpu", weights_only=True)
    directory = root / "checkpoints/v3a-plus"
    directory.mkdir(exist_ok=True)
    if (directory / "best.pt").exists():
        raise FileExistsError("v3a-plus already exists")
    save_json(report, directory / "best.json")
    save({**data, "search": report["search"], "metrics": report}, directory / "best.pt")
    return True


def main() -> None:
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/v3a/best.pt"))
    parser.add_argument("--config", type=Path, default=Path("configs/v4.yaml"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--search2", choices=SEARCH2)
    parser.add_argument("--player-trades", action="store_true",
                        help="audit a trade-enabled candidate against Hard and the styles")
    publish = parser.add_mutually_exclusive_group()
    publish.add_argument("--publish-plus", action="store_true")
    publish.add_argument("--publish-search2", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.player_trades:
        if args.publish_plus or args.publish_search2 or args.search2:
            parser.error("Trade audits cannot publish legacy presets")
        from .v5 import evaluate_candidate
        with TemporaryDirectory() as folder, worker_pool(args.workers) as pool:
            dest = Path(folder)
            candidate = export(args.checkpoint, dest / "candidate.npz")
            champion = export(Path("checkpoints/v3a-search2/best.pt"), dest / "champion.npz")
            evaluate_candidate(pool, args.workers, candidate, champion, args.games,
                               args.games, args.seed, dest)
        return
    if args.publish_search2 and not args.search2:
        parser.error("--publish-search2 requires --search2")
    if args.search2:
        if (args.publish_plus or args.checkpoint != Path("checkpoints/v3a/best.pt")
                or args.config != Path("configs/v4.yaml")):
            parser.error("--search2 uses fixed checkpoints and presets")
        if args.seed < SCREEN_SEED or args.games % 4 or not (
                320 <= args.games <= 640 or args.games == 2400):
            parser.error("Use 320-640 rotated games or 2400 for confirmation and seed >= 7000000000")
        if args.games == 2400 and args.seed < SCREEN_SEED + 1000:
            parser.error("Reserve the first 1000 seeds for screens and timing")
        if args.publish_search2 and args.games != 2400:
            parser.error("Publication requires a fresh 2400-game confirmation")
        report = audit_search2(args.search2, args.games, args.seed, args.workers)
        if args.publish_search2:
            print(f"Published v3a-search2={publish_search2(Path('.'), report)}")
        return
    search = SearchConfig(**yaml.safe_load(args.config.read_text())["serving"])
    report = dict(search=asdict(search), sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
    with TemporaryDirectory() as folder:
        dest = Path(folder)
        data = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        save({**data, "search": asdict(search)}, dest / "candidate.pt")
        players = dict(candidate=export(dest / "candidate.pt", dest / "candidate.npz"),
                       v3a=export(Path("checkpoints/v3a/best.pt"), dest / "v3a.npz"),
                       heuristic=Player())
        with worker_pool(args.workers) as pool:
            for rival in ("v3a", "heuristic"):
                report[rival] = match(pool, args.workers, players, ["candidate"] + [rival] * 3,
                                      args.games, args.seed)
        report["latency_ms"] = pinned_latency(dest / "candidate.pt", args.seed + args.games)
    print(json.dumps(report["latency_ms"]), flush=True)
    logs = Path("runs") / f"serving-{args.seed}"
    logs.mkdir(parents=True, exist_ok=True)
    save_json(report, logs / "audit.json")
    if args.publish_plus:
        print(f"Published v3a-plus={publish_plus(Path('.'), report)}")


if __name__ == "__main__":
    main()
