"""Screen distilled forecasts and confirm just the frozen winner on CPU."""
import argparse
import json
from concurrent.futures import Executor
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from catan.bots import HeuristicBot
from catan.engine import Game, Phase
from .balanced_opening import GAMES, qualifies
from .combined_search import SCREEN_GAMES, SCREEN_SEED
from .evaluate import wilson
from .league import Player, export, match
from .rival_audit import _PairedBot, rotations
from .rollout_finish import BASE, SOURCE, head_to_head
from .serving import _pin, load_bot
from .train import save, save_json, worker_pool

OPENINGS = ("distilled_blend", "distilled_full")
COMBO = "blend_rollout"
PRESETS = {name: replace(BASE, balanced_opening=name) for name in OPENINGS}
PRESETS[COMBO] = replace(PRESETS[OPENINGS[0]], endgame="rollout_12", samples=2)
SEED = 9_300_000_000
DESTINATION = Path("checkpoints/v3a-distilled")


def digests() -> dict:
    weights = Path(__file__).with_name("distilled_weights.py")
    return dict(champion_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
                weights_sha256=sha256(weights.read_text(encoding="utf-8").encode()).hexdigest())


def _batch(player: Player, modes: tuple[str, ...], seeds: range) -> list[dict]:
    champion = player.build()
    paired = _PairedBot(champion.weights, PRESETS[modes[0]])
    return [rotations(seed, paired, champion, modes) for seed in seeds]


def opening_league(pool: Executor, player: Player, modes: tuple[str, ...], seed: int,
                   games: int, path: Path) -> dict:
    """Share equal first picks. This shortcut is invalid for rollout variants."""
    if not modes or not set(modes) <= set(OPENINGS) or player.search != BASE or games % 4:
        raise ValueError("Expected opening-only rotations against the champion")
    start = perf_counter()
    stop = seed + games // 4
    tasks = [pool.submit(_batch, player, modes, range(i, min(i + 2, stop)))
             for i in range(seed, stop, 2)]
    boards = []
    for task in tasks:
        boards.extend(task.result())
        if len(boards) % 20 == 0 or len(boards) == games // 4:
            save_json(dict(boards=boards), path)
            print("Completed", len(boards) * 4, "of", games, flush=True)
    rows = {}
    for name in modes:
        wins = draws = gained = lost = 0
        changed = [0] * 4
        for board in boards:
            for seat, winner in enumerate(board["winners"][name]):
                before = board["baseline"] == seat
                after = winner == seat
                wins += after
                draws += winner is None
                gained += after and not before
                lost += before and not after
                if seat < 3:
                    actions = board["actions"][seat]
                    changed[seat] += actions[name] != actions["original"]
        low, high = wilson(wins, games)
        row = dict(seats=games, wins=wins, rate=wins / games, low=low, high=high)
        rows[name] = dict(seed=seed, games=games, field=["candidate"] + ["champion"] * 3,
                          draws=draws, table=dict(candidate=row), changed=changed,
                          gained=gained, lost=lost, seconds=perf_counter() - start)
    return rows


def timing(checkpoint: Path, seed: int) -> dict:
    """Same calls as serving.latency, retaining the first settlement subsample."""
    import torch
    torch.set_num_threads(1)
    _pin()
    bot, rival = load_bot(checkpoint), HeuristicBot()
    calls, first = [], []
    for i in range(20):
        game = Game.new(seed=seed + i)
        while not game.is_over:
            moves = game.legal_actions()
            if len(moves) == 1:
                action = moves[0]
            elif game.current_player == i % 4:
                start = perf_counter()
                action = bot.act(game, moves)
                calls.append(1000 * (perf_counter() - start))
                if game.state.phase == Phase.SETUP_SETTLEMENT and game.state.setup_index < 4:
                    first.append(calls[-1])
            else:
                action = rival.act(game, moves)
            game.step(action)
    return dict(seed=seed, games=20, choices=len(calls), mean=float(np.mean(calls)),
                p95=float(np.percentile(calls, 95)), maximum=max(calls),
                first=first, first_p95=float(np.percentile(first, 95)))


def valid_timing(row: dict, seed: int) -> bool:
    return (row["seed"] == seed and row["games"] == len(row["first"]) == 20
            and row["choices"] >= 20 and 0 < row["p95"] < float("inf")
            and all(0 < t < float("inf") for t in row["first"])
            and row["first_p95"] == float(np.percentile(row["first"], 95)))


def select(rows: dict) -> str:
    if rows.keys() != PRESETS.keys():
        raise ValueError("Incomplete screen")
    ratios = {}
    for name, preset in PRESETS.items():
        result = rows[name]
        row, times = result["table"]["candidate"], result["latency_ms"]
        if (result["search"] != asdict(preset) or result["seed"] != SCREEN_SEED
                or result["games"] != SCREEN_GAMES or row["seats"] != SCREEN_GAMES
                or result["field"] != ["candidate"] + ["champion"] * 3
                or not 0 <= row["wins"] <= SCREEN_GAMES
                or not valid_timing(times, SCREEN_SEED + SCREEN_GAMES)):
            raise ValueError(f"Unmatched screen for {name}")
        ratios[name] = max(times["p95"] / 50, times["first_p95"] / 600)
    eligible = [k for k in PRESETS if ratios[k] < 1]
    if not eligible:
        return min(PRESETS, key=ratios.__getitem__)
    return max(eligible, key=lambda k: rows[k]["table"]["candidate"]["wins"])


def passed(report: dict) -> bool:
    selected = select(report["screen"])
    times = report["latency_ms"]
    return (selected == report["selected"] and report["champion"]["seed"] == SEED
            and not any(report[k].get("player_trades") or report[k].get("mixed")
                        for k in ("champion", "heuristic"))
            and qualifies(report, PRESETS[selected]) and valid_timing(times, SEED + GAMES)
            and times["first_p95"] < 600)


def install(report: dict) -> None:
    import torch
    from .model import load_model

    if not passed(report) or not digests().items() <= report.items():
        raise ValueError("Failed gate or changed weights")
    data = torch.load(SOURCE, map_location="cpu", weights_only=True)
    DESTINATION.mkdir(exist_ok=False)
    pending = DESTINATION / "best.pending"
    save({**data, "search": report["search"], "metrics": report}, pending)
    model = load_model(pending)
    if model.search != PRESETS[report["selected"]] or any(
            not torch.equal(data["model"][k], v) for k, v in model.state_dict().items()):
        raise ValueError("Checkpoint failed verification")
    save_json(report, DESTINATION / "best.json")
    pending.rename(DESTINATION / "best.pt")


def screen(output: Path, workers: int) -> None:
    import torch
    torch.set_num_threads(1)
    output.mkdir(exist_ok=False)
    report = digests()
    champion = export(SOURCE, output / "champion.npz")
    data = torch.load(SOURCE, map_location="cpu", weights_only=True)
    with worker_pool(workers) as pool:
        rows = opening_league(pool, champion, OPENINGS, SCREEN_SEED, SCREEN_GAMES,
                              output / "openings.json")
        print(rows, flush=True)
        combo = replace(champion, search=PRESETS[COMBO])
        rows[COMBO] = head_to_head(pool, combo, champion, SCREEN_SEED, SCREEN_GAMES,
                                   output / "combo.json")
    with worker_pool(1) as pool:
        for name, row in rows.items():
            row["search"] = asdict(PRESETS[name])
            candidate = output / f"{name}.pt"
            save({**data, "search": row["search"]}, candidate)
            row["latency_ms"] = pool.submit(timing, candidate, SCREEN_SEED + SCREEN_GAMES).result()
            print(name, row, flush=True)
    selected = select(rows)
    if report != digests():
        raise ValueError("Weights changed during screen")
    report.update(selected=selected, screen=rows, search=asdict(PRESETS[selected]))
    save_json(report, output / "frozen.json")
    print("Frozen", selected, flush=True)


def confirm(output: Path, workers: int, publish: bool) -> None:
    import torch
    torch.set_num_threads(1)
    report = json.loads((output / "frozen.json").read_text(encoding="utf-8"))
    selected = select(report["screen"])
    if (report["selected"] != selected or report["search"] != asdict(PRESETS[selected])
            or not digests().items() <= report.items()):
        raise ValueError("Changed settings or weights")
    folder = output / "confirmation"
    folder.mkdir(exist_ok=False)
    candidate = folder / "candidate.pt"
    data = torch.load(SOURCE, map_location="cpu", weights_only=True)
    save({**data, "search": report["search"]}, candidate)
    player = export(candidate, folder / "candidate.npz")
    if player.search != PRESETS[selected]:
        raise ValueError("Candidate settings changed")
    champion = replace(player, search=BASE)
    audit = folder / "audit.json"
    with worker_pool(workers) as pool:
        boards = folder / "boards.json"
        if selected == COMBO:
            result = head_to_head(pool, player, champion, SEED, GAMES, boards)
        else:
            result = opening_league(pool, champion, (selected,), SEED, GAMES, boards)[selected]
        report["champion"] = result
        print(result, flush=True)
        save_json(report, audit)
        players = dict(candidate=player, heuristic=Player())
        report["heuristic"] = match(pool, workers, players, ["candidate"] + ["heuristic"] * 3,
                                    GAMES, SEED)
        print(report["heuristic"], flush=True)
        save_json(report, audit)
    with worker_pool(1) as pool:
        report["latency_ms"] = pool.submit(timing, candidate, SEED + GAMES).result()
    if not digests().items() <= report.items():
        raise ValueError("Weights changed during confirmation")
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
