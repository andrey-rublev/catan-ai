"""Matched screen and one frozen confirmation for public robber decisions."""
import argparse
import json
from collections import defaultdict
from concurrent.futures import Executor
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from catan.engine import Game, Phase, actions as A
from .balanced_opening import GAMES, qualifies
from .combined_search import SCREEN_GAMES, SCREEN_SEED
from .distilled_audit import timing, valid_timing
from .evaluate import wilson
from .league import Player, export, match
from .robber_pressure import MODES
from .rollout_finish import BASE, SOURCE
from .search import SearchBot
from .train import save, save_json, worker_pool

SEED = 9_500_000_000
PRESETS = {name: replace(BASE, endgame=name) for name in MODES}
DESTINATION = Path("checkpoints/v3a-robber-pressure")


def rotations(seed: int, champion: SearchBot, bots: dict[str, SearchBot]) -> dict:
    """One candidate per rotation. Share identical play, including the baseline."""
    outcomes = {key: [None] * 4 for key in bots}
    baseline = None
    pending = [(Game.new(seed=seed), [(k, p) for k in bots for p in range(4)] + [("", -1)])]
    while pending:
        game, entries = pending.pop()
        while not game.is_over:
            moves = game.legal_actions()
            if len(moves) == 1:
                game.step(moves[0])
                continue
            p = game.current_player
            phase = game.state.phase
            if phase != Phase.ROBBER and not (phase == Phase.PRE_ROLL and A.KNIGHT in moves):
                game.step(champion.act(game, moves))
                continue
            groups = defaultdict(list)
            choices = {}
            for name, seat in entries:
                key = name if p == seat else ""
                if key not in choices:
                    choices[key] = bots.get(key, champion).act(game, moves)
                groups[choices[key]].append((name, seat))
            move, entries = groups.popitem()
            for other, subset in groups.items():
                branch = game.clone()
                branch.step(other)
                pending.append((branch, subset))
            game.step(move)
        for name, seat in entries:
            if name:
                outcomes[name][seat] = game.winner
            else:
                baseline = game.winner
    return dict(seed=seed, baseline=baseline, winners=outcomes)


def _batch(player: Player, modes: tuple[str, ...], seeds: range) -> list[dict]:
    champion = player.build()
    bots = {k: SearchBot(champion.weights, PRESETS[k]) for k in modes}
    return [rotations(i, champion, bots) for i in seeds]


def tournament(pool: Executor, player: Player, modes: tuple[str, ...], seed: int,
               games: int, path: Path) -> dict:
    if player.search != BASE or games < 4 or games % 4:
        raise ValueError("Expected champion and complete rotations")
    start = perf_counter()
    stop = seed + games // 4
    tasks = [pool.submit(_batch, player, modes, range(i, min(i + 2, stop)))
             for i in range(seed, stop, 2)]
    boards = []
    for task in tasks:
        boards.extend(task.result())
        if len(boards) % 20 == 0 or len(boards) == games // 4:
            save_json(dict(boards=boards), path)
            print(len(boards) * 4, "of", games, flush=True)
    results = {}
    for mode in modes:
        wins = gained = lost = draws = 0
        for board in boards:
            for p, winner in enumerate(board["winners"][mode]):
                wins += winner == p
                draws += winner is None
                gained += winner == p != board["baseline"]
                lost += board["baseline"] == p != winner
        low, high = wilson(wins, games)
        row = dict(seats=games, wins=wins, rate=wins/games, low=low, high=high)
        results[mode] = dict(field=["candidate"] + ["champion"] * 3, games=games,
                             seed=seed, table=dict(candidate=row), draws=draws, gained=gained,
                             lost=lost, seconds=perf_counter() - start)
    return results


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


def digests() -> dict:
    code = sha256()
    for name in ("search.py", "robber_pressure.py"):
        code.update(Path(__file__).with_name(name).read_text(encoding="utf-8").encode())
    return dict(champion_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
                planner_sha256=code.hexdigest())


def install(report: dict) -> None:
    import torch
    from .model import load_model

    if not passed(report) or not digests().items() <= report.items():
        raise ValueError("Failed gate or changed source")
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
        rows = tournament(pool, champion, MODES, SCREEN_SEED, SCREEN_GAMES, output / "boards.json")
    with worker_pool(1) as pool:
        for name, row in rows.items():
            row["search"] = asdict(PRESETS[name])
            candidate = output / f"{name}.pt"
            save({**data, "search": row["search"]}, candidate)
            times = pool.submit(timing, candidate, SCREEN_SEED + SCREEN_GAMES).result()
            row["latency_ms"] = times
            print(name, row["table"], times["p95"], times["first_p95"], flush=True)
    selected = select(rows)
    if report != digests():
        raise ValueError("Source changed during screen")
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
        raise ValueError("Changed settings or source")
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
        results = tournament(pool, champion, (selected,), SEED, GAMES, folder / "boards.json")
        report["champion"] = results[selected]
        print(report["champion"], flush=True)
        save_json(report, audit)
        players = dict(candidate=player, heuristic=Player())
        report["heuristic"] = match(pool, workers, players, ["candidate"] + ["heuristic"] * 3,
                                    GAMES, SEED)
        save_json(report, audit)
    with worker_pool(1) as pool:
        report["latency_ms"] = pool.submit(timing, candidate, SEED + GAMES).result()
    if not digests().items() <= report.items():
        raise ValueError("Source changed during confirmation")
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
