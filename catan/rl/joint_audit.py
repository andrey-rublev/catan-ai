"""Freeze the paired screen, then confirm one configuration on independent boards."""
import argparse
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from .balanced_opening import GAMES, qualifies
from .distilled_audit import timing, valid_timing
from .evaluate import wilson
from .joint_league import halve, play, select, summarize
from .joint_search import digests
from .league import Player, export, match
from .rollout_finish import BASE, SOURCE
from .search import JointSearch
from .train import save, save_json, worker_pool

SEED = 9_600_000_000
DESTINATION = Path("checkpoints/v3a-joint")


def verify(report: dict) -> JointSearch:
    selected = select(report)
    if (report["selected"] != selected or report["search"] != report["rows"][selected]["search"]
            or not digests().items() <= report.items()):
        raise ValueError("Changed selection, planner or champion")
    return JointSearch(**report["search"])


def passed(report: dict) -> bool:
    try:
        config = verify(report)
        times = report["latency_ms"]
        field = report["champion"]
        if any(report[k].get("mixed") or report[k].get("player_trades")
               or type(report[k]["table"]["candidate"]["wins"]) is not int
               for k in ("champion", "heuristic")):
            return False
        return (field["seed"] == SEED and qualifies(report, config)
                and valid_timing(times, SEED + GAMES) and times["first_p95"] < 600)
    except (KeyError, TypeError, ValueError, IndexError):
        return False


def install(report: dict) -> None:
    import torch
    from .model import load_model

    if not passed(report):
        raise ValueError("Failed promotion checks")
    data = torch.load(SOURCE, map_location="cpu", weights_only=True)
    DESTINATION.mkdir(exist_ok=False)
    pending = DESTINATION / "best.pending"
    save({**data, "search": report["search"], "metrics": report}, pending)
    model = load_model(pending)
    if model.search != verify(report) or any(
            not torch.equal(data["model"][k], v) for k, v in model.state_dict().items()):
        raise ValueError("Checkpoint failed verification")
    save_json(report, DESTINATION / "best.json")
    pending.rename(DESTINATION / "best.pt")


def screen(output: Path, workers: int) -> None:
    import torch
    torch.set_num_threads(1)
    report = json.loads((output / "timings.json").read_text(encoding="utf8"))
    if not digests().items() <= report.items():
        raise ValueError("Source changed since timing")
    folder = output / "screen"
    folder.mkdir(exist_ok=False)
    player = export(SOURCE, folder / "champion.npz")
    with worker_pool(workers) as pool:
        report["trace"] = halve(pool, player, report["rows"], folder)
    selected = select(report)
    report.update(selected=selected, search=report["rows"][selected]["search"])
    verify(report)
    save_json(report, folder / "frozen.json")
    print("Frozen", selected, report["search"], flush=True)


def confirm(output: Path, workers: int, publish: bool) -> None:
    import torch
    torch.set_num_threads(1)
    frozen = (output / "screen" / "frozen.json").read_bytes()
    report = json.loads(frozen)
    config = verify(report)
    report["frozen_sha256"] = sha256(frozen).hexdigest()
    folder = output / "confirmation"
    folder.mkdir(exist_ok=False)
    candidate = folder / "candidate.pt"
    data = torch.load(SOURCE, map_location="cpu", weights_only=True)
    save({**data, "search": report["search"]}, candidate)
    player = export(candidate, folder / "candidate.npz")
    if player.search != config:
        raise ValueError("Unexpected candidate settings")
    audit = folder / "audit.json"
    with worker_pool(workers) as pool:
        start = perf_counter()
        boards = play(pool, replace(player, search=BASE), {"candidate": config},
                      range(SEED, SEED + GAMES//4), folder / "boards.json")
        result = summarize(boards, ["candidate"], SEED)
        counts = result["results"]["candidate"]
        wins = counts["wins"]
        low, high = wilson(wins, GAMES)
        row = dict(wins=wins, seats=GAMES, rate=wins/GAMES, low=low, high=high)
        report["champion"] = dict(
            field=["candidate"] + ["champion"] * 3, games=GAMES, seed=SEED,
            baseline=result["baseline"], gained=counts["gained"], lost=counts["lost"],
            draws=counts["draws"], table=dict(candidate=row), seconds=perf_counter()-start)
        print(report["champion"], flush=True)
        save_json(report, audit)
        report["heuristic"] = match(pool, workers, dict(candidate=player, heuristic=Player()),
                                    ["candidate"] + ["heuristic"] * 3, GAMES, SEED)
        print(report["heuristic"], flush=True)
        save_json(report, audit)
    with worker_pool(1) as pool:
        report["latency_ms"] = pool.submit(timing, candidate, SEED + GAMES).result()
    verify(report)
    report["passed"] = passed(report)
    save_json(report, audit)
    print(report["latency_ms"], "passed =", report["passed"], flush=True)
    if publish and report["passed"]:
        install(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "confirm"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if args.stage == "screen":
        screen(args.output, args.workers)
    else:
        confirm(args.output, args.workers, args.publish)
