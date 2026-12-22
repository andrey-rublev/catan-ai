"""Paired games and deterministic halving over nested prefixes of one board list."""
from collections import defaultdict
from concurrent.futures import Executor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter, process_time

from catan.engine import Game
from .combined_search import SCREEN_SEED
from .joint_search import BOARDS, CONTROLS, FALLBACK, fits, latin
from .league import Player
from .rollout_finish import BASE
from .search import JointSearch, SearchBot
from .train import save_json


def rotations(seed: int, champion: SearchBot, bots: dict[str, SearchBot]) -> dict:
    """Split on *any* disagreement, including setup, copying the engine RNG too."""
    winners = {name: [None] * 4 for name in bots}
    entries = [(name, seat) for name in bots for seat in range(4)]
    pending = [(Game.new(seed=seed), entries + [("", -1)])]
    baseline = None
    while pending:
        game, group = pending.pop()
        while not game.is_over:
            moves = game.legal_actions()
            if len(moves) == 1:
                game.step(moves[0])
                continue
            choices = {}
            branches = defaultdict(list)
            for name, seat in group:
                actor = name if seat == game.current_player else ""
                if actor not in choices:
                    choices[actor] = bots.get(actor, champion).act(game, moves)
                branches[choices[actor]].append((name, seat))
            action, group = branches.popitem()
            for move, subset in branches.items():
                branch = game.clone()
                branch.step(move)
                pending.append((branch, subset))
            game.step(action)
        for name, seat in group:
            if name:
                winners[name][seat] = game.winner
            else:
                baseline = game.winner
    return dict(seed=seed, baseline=baseline, winners=winners)


def _board(seed: int, player: Player, configs: dict[str, JointSearch]) -> dict:
    start = process_time()
    champion = player.build()
    bots = {name: SearchBot(champion.weights, cfg) for name, cfg in configs.items()}
    board = rotations(seed, champion, bots)
    board["cpu"] = process_time() - start
    return board


def play(pool: Executor, player: Player, configs: dict[str, JointSearch], seeds: range,
         path: Path) -> list[dict]:
    if player.search != BASE or not configs:
        raise ValueError("Expected champion and at least one challenger")
    start = perf_counter()
    tasks = [pool.submit(_board, seed, player, configs) for seed in seeds]
    boards = []
    for task in tasks:
        boards.append(task.result())
        if len(boards) % 12 == 0 or len(boards) == len(tasks):
            save_json(dict(boards=boards), path)
            print(path.name, len(boards), "/", len(tasks), "boards",
                  round(perf_counter() - start), "s", flush=True)
    return boards


def summarize(boards: list[dict], names: list[str], seed: int) -> dict:
    stats = {name: dict(wins=0, gained=0, lost=0, draws=0) for name in names}
    baseline = 0
    for i, board in enumerate(boards):
        if board["seed"] != seed + i or board["baseline"] not in (None, 0, 1, 2, 3):
            raise ValueError("Mismatched boards")
        baseline += board["baseline"] is not None
        for name, row in stats.items():
            winners = board["winners"][name]
            if len(winners) != 4 or not set(winners) <= {None, 0, 1, 2, 3}:
                raise ValueError("Invalid seat rotations")
            for p, winner in enumerate(winners):
                row["wins"] += p == winner
                row["draws"] += winner is None
                row["gained"] += winner == p != board["baseline"]
                row["lost"] += board["baseline"] == p != winner
    return dict(seed=seed, games=4 * len(boards), baseline=baseline, results=stats)


def eligible(rows: dict) -> dict[str, JointSearch]:
    sampled = latin()
    design = CONTROLS | sampled
    if not any(fits(rows[k]["latency_ms"]) for k in ("fast_pair", "fast_triple")):
        design["light_tile"] = FALLBACK
    if rows.keys() != design.keys() or any(
            rows[k]["search"] != asdict(cfg) for k, cfg in design.items()):
        raise ValueError("Changed experimental design")
    allowed = {k: cfg for k, cfg in design.items() if fits(rows[k]["latency_ms"])}
    if not allowed.keys() - sampled.keys():
        raise ValueError("No control within budget")
    return allowed


def advance(active: list[str], stage: dict, count: int) -> list[str]:
    stats = stage["results"]
    if (stage["seed"] != SCREEN_SEED or stage["games"] != count * 4
            or set(active) != stats.keys() or not 0 <= stage["baseline"] <= count):
        raise ValueError("Invalid stage")
    for row in stats.values():
        if (any(type(v) is not int or v < 0 for v in row.values())
                or row["wins"] + row["draws"] > count * 4
                or row["lost"] > stage["baseline"]
                or row["wins"] != stage["baseline"] + row["gained"] - row["lost"]):
            raise ValueError("Invalid paired counts")
    sampled = set(latin())
    controls = [k for k in active if k not in sampled]
    ranked = sorted((k for k in active if k in sampled), key=lambda k: -stats[k]["wins"])
    if count == BOARDS[-1]:
        best = max(controls + ranked, key=lambda k: stats[k]["wins"])
        if 100 * (stats[best]["wins"] - stage["baseline"]) >= 2 * stage["games"]:
            return [best]
        return [max(controls, key=lambda k: stats[k]["wins"])]
    keep = set(controls + ranked[:(len(ranked) + 1) // 2])
    return [k for k in active if k in keep]


def select(report: dict) -> str:
    active = list(eligible(report["rows"]))
    for stage, count in zip(report["trace"], BOARDS, strict=True):
        active = advance(active, stage, count)
    return active[0]


def halve(pool: Executor, player: Player, rows: dict, folder: Path) -> list[dict]:
    configs = eligible(rows)
    active = list(configs)
    trace, boards = [], []
    for count in BOARDS:
        seeds = range(SCREEN_SEED + len(boards), SCREEN_SEED + count)
        boards.extend(play(pool, player, {k: configs[k] for k in active}, seeds,
                           folder / f"stage-{count}.json"))
        stage = summarize(boards, active, SCREEN_SEED)
        stage["cpu_seconds"] = sum(b["cpu"] for b in boards)
        trace.append(stage)
        save_json(dict(trace=trace), folder / "progress.json")
        active = advance(active, stage, count)
        print(count, {k: v["wins"] for k, v in stage["results"].items()},
              "keeping", active, flush=True)
    return trace
