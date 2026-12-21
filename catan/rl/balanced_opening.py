"""CPU confirmation for search variants. Only publish a passing run."""
import argparse
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .evaluate import wilson
from .league import Player, export, match
from .search import SearchConfig
from .serving import SEARCH2, pinned_latency
from .train import save, save_json, worker_pool

GAMES = 2400
PRESET = replace(SEARCH2["forecast"], balanced_opening=True)
SOURCE = Path("checkpoints/v3a-search2/best.pt")
DESTINATION = Path("checkpoints/v3a-balanced")
ENDGAME = replace(SEARCH2["forecast"], endgame=True)
ENDGAME_DESTINATION = Path("checkpoints/v3a-endgame")


def qualifies(report: dict, preset: SearchConfig = PRESET) -> bool:
    seed = report["champion"]["seed"]
    # Earlier balanced-opening reports predate the optional endgame flag.
    if {"endgame": False, **report["search"]} != asdict(preset):
        return False
    for name in ("champion", "heuristic"):
        field = report[name]
        row = field["table"]["candidate"]
        if (field["games"] != GAMES or field["seed"] != seed
                or field["field"] != ["candidate"] + [name] * 3
                or row["seats"] != GAMES or not 0 <= row["wins"] <= GAMES):
            return False
    timing = report["latency_ms"]
    return (wilson(report["champion"]["table"]["candidate"]["wins"], GAMES)[0] > .25
            and report["heuristic"]["table"]["candidate"]["wins"] >= 1104
            and timing["seed"] == seed + GAMES and timing["games"] == 20
            and timing["choices"] > 0 and 0 < timing["p95"] < 50)


def audit(seed: int, workers: int, output: Path, publish: bool, *, endgame: bool = False) -> None:
    import torch

    torch.set_num_threads(1)
    preset = ENDGAME if endgame else PRESET
    destination = ENDGAME_DESTINATION if endgame else DESTINATION
    if output.exists():
        raise FileExistsError(output)
    if publish and destination.exists():
        raise FileExistsError(destination)
    report = dict(search=asdict(preset), champion_sha256=sha256(SOURCE.read_bytes()).hexdigest())
    data = torch.load(SOURCE, map_location="cpu", weights_only=True)
    with TemporaryDirectory() as folder:
        dest = Path(folder)
        candidate = dest / "candidate.pt"
        save({**data, "search": report["search"]}, candidate)
        champion = export(SOURCE, dest / "champion.npz")
        challenger = export(candidate, dest / "candidate.npz")
        if champion.search != SEARCH2["forecast"] or challenger.search != preset:
            raise ValueError("Unexpected search configuration")
        players = dict(candidate=challenger, champion=champion, heuristic=Player())
        with worker_pool(workers) as pool:
            for rival in ("champion", "heuristic"):
                report[rival] = match(pool, workers, players, ["candidate"] + [rival] * 3,
                                      GAMES, seed)
                save_json(report, output)
        with worker_pool(1) as pool:
            report["latency_ms"] = pool.submit(pinned_latency, candidate, seed + GAMES).result()
    if sha256(SOURCE.read_bytes()).hexdigest() != report["champion_sha256"]:
        raise ValueError("Champion changed during evaluation")
    report["passed"] = qualifies(report, preset)
    save_json(report, output)
    print(json.dumps(report["latency_ms"]), "passed =", report["passed"], flush=True)
    if publish and report["passed"]:
        destination.mkdir(exist_ok=False)
        save_json(report, destination / "best.json")
        save({**data, "search": report["search"], "metrics": report}, destination / "best.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--endgame", action="store_true", help="audit endgame tactics instead")
    args = parser.parse_args()
    audit(args.seed, args.workers, args.output, args.publish, endgame=args.endgame)


if __name__ == "__main__":
    main()
