"""Matched CPU screen and single confirmation of short rollout finishes."""
import argparse
import json
from concurrent.futures import Executor
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from catan.engine import Game
from .balanced_opening import GAMES, qualifies
from .combined_search import PRESETS as COMBINED, SCREEN_GAMES, SCREEN_SEED
from .evaluate import wilson
from .league import Player, export, match
from .search import SearchBot
from .serving import pinned_latency
from .train import save, save_json, worker_pool

SOURCE = Path("checkpoints/v3a-combined/best.pt")
DESTINATION = Path("checkpoints/v3a-rollout-finish")
BASE = COMBINED["adaptive"]
PRESETS = {mode: replace(BASE, endgame=mode) for mode in ("rollout_12", "rollout_36")}
CONFIRM_SEED = 9_100_000_000


def rotations(seed: int, candidate: SearchBot, champion: SearchBot) -> list[int | None]:
    """Run four games, sharing identical prefixes until the policies disagree.

    Both planners are stateless and seed search from the observation. At a
    fork only the rotation with the current seat as candidate can diverge.
    """
    winners = [None] * 4
    pending = [(Game.new(seed=seed), set(range(4)))]
    while pending:
        game, seats = pending.pop()
        while not game.is_over:
            moves = game.legal_actions()
            p = game.current_player
            if len(moves) == 1:
                action = moves[0]
            elif seats == {p}:
                action = candidate.act(game, moves)
            else:
                action = champion.act(game, moves)
                if p in seats:
                    alternative = candidate.act(game, moves)
                    if alternative != action:
                        split = game.clone()
                        split.step(alternative)
                        pending.append((split, {p}))
                        seats.remove(p)
            game.step(action)
        for seat in seats:
            winners[seat] = game.winner
    return winners


def _boards(challenger: Player, opponent: Player, seeds: range) -> list[list[int | None]]:
    candidate, champion = challenger.build(), opponent.build()
    return [rotations(seed, candidate, champion) for seed in seeds]


def head_to_head(pool: Executor, candidate: Player, champion: Player, seed: int,
                 games: int, path: Path) -> dict:
    start = perf_counter()
    tasks = [pool.submit(_boards, candidate, champion, range(i, min(i + 4, seed + games // 4)))
             for i in range(seed, seed + games // 4, 4)]
    boards = []
    for task in tasks:
        boards.extend(task.result())
        save_json(dict(seed=seed, winners=boards), path)
        if len(boards) % 40 == 0 or len(boards) == games // 4:
            print("Completed", len(boards) * 4, "of", games, flush=True)
    wins = sum(w == seat for board in boards for seat, w in enumerate(board))
    draws = sum(board.count(None) for board in boards)
    low, high = wilson(wins, games)
    row = dict(seats=games, wins=wins, rate=wins / games, low=low, high=high)
    return dict(field=["candidate"] + ["champion"] * 3, seed=seed, games=games,
                draws=draws, table=dict(candidate=row), seconds=perf_counter() - start)


def select(rows: dict) -> str:
    if rows.keys() != PRESETS.keys():
        raise ValueError("Incomplete screen")
    for name, preset in PRESETS.items():
        result = rows[name]
        row, timing = result["table"]["candidate"], result["latency_ms"]
        if (result["search"] != asdict(preset) or result["seed"] != SCREEN_SEED
                or result["games"] != SCREEN_GAMES or row["seats"] != SCREEN_GAMES
                or result["field"] != ["candidate"] + ["champion"] * 3
                or not 0 <= row["wins"] <= SCREEN_GAMES
                or timing["seed"] != SCREEN_SEED + SCREEN_GAMES or timing["games"] != 20
                or timing["choices"] <= 0 or not 0 < timing["p95"] < float("inf")):
            raise ValueError(f"Unmatched screen for {name}")
    eligible = [k for k in PRESETS if rows[k]["latency_ms"]["p95"] < 50]
    if not eligible:
        return min(PRESETS, key=lambda k: rows[k]["latency_ms"]["p95"])
    return max(eligible, key=lambda k: rows[k]["table"]["candidate"]["wins"])


def passed(report: dict) -> bool:
    selected = select(report["screen"])
    return (selected == report["selected"] and report["champion"]["seed"] == CONFIRM_SEED
            and not any(report[k].get("player_trades") or report[k].get("mixed")
                        for k in ("champion", "heuristic"))
            and qualifies(report, PRESETS[selected]))


def install(report: dict) -> None:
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
    champion = export(SOURCE, output / "champion.npz")
    if champion.search != BASE:
        raise ValueError("Expected v3a-combined")
    data = torch.load(SOURCE, map_location="cpu", weights_only=True)
    rows = {}
    with worker_pool(workers) as pool:
        for name, preset in PRESETS.items():
            print("Screening", name, flush=True)
            save({**data, "search": asdict(preset)}, output / f"{name}.pt")
            result = head_to_head(pool, replace(champion, search=preset), champion,
                                  SCREEN_SEED, SCREEN_GAMES, output / f"{name}.json")
            rows[name] = dict(search=asdict(preset), **result)
    with worker_pool(1) as pool:
        for name, row in rows.items():
            row["latency_ms"] = pool.submit(pinned_latency, output / f"{name}.pt",
                                             SCREEN_SEED + SCREEN_GAMES).result()
            print(name, row, flush=True)
    selected = select(rows)
    frozen = output / "frozen.json"
    save_json(dict(champion_sha256=digest, selected=selected, screen=rows,
                   search=asdict(PRESETS[selected])), frozen)
    report = json.loads(frozen.read_text(encoding="utf-8"))
    print("Frozen", report["selected"], flush=True)
    candidate = output / f"{selected}.pt"
    challenger = export(candidate, output / "candidate.npz")
    if (asdict(challenger.search) != report["search"]
            or sha256(SOURCE.read_bytes()).hexdigest() != digest):
        raise ValueError("Candidate or champion changed")
    audit = output / "audit.json"
    with worker_pool(workers) as pool:
        report["champion"] = head_to_head(pool, challenger, champion, CONFIRM_SEED,
                                          GAMES, output / "confirmation.json")
        print(report["champion"], flush=True)
        save_json(report, audit)
        players = dict(candidate=challenger, heuristic=Player())
        report["heuristic"] = match(pool, workers, players, ["candidate"] + ["heuristic"] * 3,
                                    GAMES, CONFIRM_SEED)
        save_json(report, audit)
    with worker_pool(1) as pool:
        report["latency_ms"] = pool.submit(pinned_latency, candidate, CONFIRM_SEED + GAMES).result()
    report["passed"] = passed(report)
    save_json(report, audit)
    print(report["latency_ms"], "passed =", report["passed"], flush=True)
    if publish and report["passed"]:
        install(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    run(args.output, args.workers, args.publish)
