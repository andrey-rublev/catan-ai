"""Matched CPU screen and single held-out confirmation for combined search."""
import argparse
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .balanced_opening import GAMES, PRESET, SOURCE, qualifies
from .league import Player, export, match
from .serving import SEARCH2, pinned_latency
from .train import save, save_json, worker_pool

SCREEN_SEED = 8_921_000_000
SCREEN_GAMES = 320
CONFIRM_SEED = 9_000_000_000
DESTINATION = SOURCE.parent.with_name("v3a-combined")
BASE = replace(PRESET, endgame=True)
PRESETS = {
    "combined": BASE,
    "light": replace(BASE, balanced_opening="light_prior"),
    "finish": replace(BASE, endgame="finish_only"),
    "light_finish": replace(BASE, balanced_opening="light_prior", endgame="finish_only"),
    "adaptive": replace(BASE, adaptive=True),
}


def select(rows: dict) -> str:
    """Only compare complete, matched screens. Preset order breaks ties."""
    if rows.keys() != PRESETS.keys():
        raise ValueError("Incomplete screen")
    wins = {}
    for name, preset in PRESETS.items():
        result = rows[name]
        row = result["table"]["candidate"]
        if (result["search"] != asdict(preset) or result["seed"] != SCREEN_SEED
                or result["games"] != SCREEN_GAMES or row["seats"] != SCREEN_GAMES
                or result["field"] != ["candidate"] + ["champion"] * 3
                or not 0 <= row["wins"] <= SCREEN_GAMES):
            raise ValueError(f"Unmatched screen for {name}")
        wins[name] = row["wins"]
    return max(PRESETS, key=wins.__getitem__)


def screen(champion: Player, workers: int, output: Path, digest: str) -> dict:
    rows = {}
    with worker_pool(workers) as pool:
        for name, preset in PRESETS.items():
            print("Screening", name, flush=True)
            players = dict(champion=champion, candidate=replace(champion, search=preset))
            result = match(pool, workers, players, ["candidate"] + ["champion"] * 3,
                           SCREEN_GAMES, SCREEN_SEED)
            rows[name] = dict(search=asdict(preset), **result)
    selected = select(rows)
    frozen = dict(champion_sha256=digest, screen=rows, selected=selected,
                  search=asdict(PRESETS[selected]))
    with output.open("x", encoding="utf-8") as stream:
        json.dump(frozen, stream, allow_nan=False, indent=2)
        stream.write("\n")
    print("Frozen", selected, flush=True)
    return frozen


def passed(report: dict) -> bool:
    selected = select(report["screen"])
    return (report["selected"] == selected and report["champion"]["seed"] == CONFIRM_SEED
            and qualifies(report, PRESETS[selected]))


def install(report: dict) -> None:
    """Publish only a verified new model in a fresh, normally inherited directory."""
    import torch
    from .model import load_model

    if not passed(report) or sha256(SOURCE.read_bytes()).hexdigest() != report["champion_sha256"]:
        raise ValueError("Failed gate or changed champion")
    data = torch.load(SOURCE, map_location="cpu", weights_only=True)
    DESTINATION.mkdir(exist_ok=False)
    pending = DESTINATION / "best.pending"
    save({**data, "search": report["search"], "metrics": report}, pending)
    model = load_model(pending)
    if model.search != PRESETS[report["selected"]] or any(
            not torch.equal(data["model"][k], v) for k, v in model.state_dict().items()):
        raise ValueError("Published settings or weights differ from the candidate")
    save_json(report, DESTINATION / "best.json")
    pending.rename(DESTINATION / "best.pt")


def run(output: Path, workers: int, publish: bool) -> None:
    import torch

    torch.set_num_threads(1)
    output.mkdir(exist_ok=False)
    digest = sha256(SOURCE.read_bytes()).hexdigest()
    with TemporaryDirectory() as folder:
        dest = Path(folder)
        champion = export(SOURCE, dest / "champion.npz")
        if champion.search != SEARCH2["forecast"]:
            raise ValueError("Expected v3a-search2")
        report = screen(champion, workers, output / "frozen.json", digest)
        if sha256(SOURCE.read_bytes()).hexdigest() != digest:
            raise ValueError("Champion changed during screening")
        data = torch.load(SOURCE, map_location="cpu", weights_only=True)
        candidate = dest / "candidate.pt"
        save({**data, "search": report["search"]}, candidate)
        challenger = export(candidate, dest / "candidate.npz")
        if challenger.search != PRESETS[report["selected"]]:
            raise ValueError("Candidate differs from frozen settings")
        players = dict(candidate=challenger, champion=champion, heuristic=Player())
        audit = output / "audit.json"
        with worker_pool(workers) as pool:
            for rival in ("champion", "heuristic"):
                report[rival] = match(pool, workers, players, ["candidate"] + [rival] * 3,
                                      GAMES, CONFIRM_SEED)
                save_json(report, audit)
        with worker_pool(1) as pool:
            report["latency_ms"] = pool.submit(pinned_latency, candidate, CONFIRM_SEED + GAMES).result()
    report["passed"] = passed(report)
    save_json(report, audit)
    print(json.dumps(report["latency_ms"]), "passed =", report["passed"], flush=True)
    if publish and report["passed"]:
        install(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new experiment directory")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    run(args.output, args.workers, args.publish)


if __name__ == "__main__":
    main()
