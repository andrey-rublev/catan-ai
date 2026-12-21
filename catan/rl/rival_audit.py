"""Matched CPU screen, frozen confirmation and gated publication of rival setup search."""
import argparse
import json
from concurrent.futures import Executor
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter
from typing import Sequence

from catan.engine import Game, Phase, PublicView
from .balanced_opening import GAMES, qualifies
from .combined_search import SCREEN_GAMES, SCREEN_SEED
from .evaluate import wilson
from .forecast import opening_options
from .league import Player, export, match
from .rollout_finish import BASE, SOURCE
from .search import SearchBot
from .serving import pinned_latency
from .train import save, save_json, worker_pool

PRESETS = {mode: replace(BASE, balanced_opening=mode)
           for mode in ("rival_blend", "rival_full")}
CONFIRM_SEED = 9_200_000_000
DESTINATION = Path("checkpoints/v3a-rival-opening")


class _PairedBot(SearchBot):
    """Record the incumbent and challenger choices on the same observation."""

    options: dict[str, int]

    def _opening(self, view: PublicView, moves: Sequence[int], rng: Random,
                 prior: dict[int, float]) -> int:
        self.options = opening_options(self, view, moves, rng, prior)
        return self.options["original"]


def _finish(game: Game, champion: SearchBot) -> int | None:
    while not game.is_over:
        moves = game.legal_actions()
        game.step(moves[0] if len(moves) == 1 else champion.act(game, moves))
    return game.winner


def rotations(seed: int, paired: _PairedBot, champion: SearchBot,
              modes: Sequence[str]) -> dict:
    """Fork only when a candidate seat chooses a different first settlement.

    Each rotation has one candidate and only its first pick can differ. Once
    that move has been played, every remaining decision uses the champion.
    """
    game = Game.new(seed=seed)
    forks = {}
    changes = {name: {} for name in modes}
    actions = []
    while game.state.setup_index < 3:
        moves = game.legal_actions()
        if game.state.phase == Phase.SETUP_SETTLEMENT:
            seat = game.current_player
            original = paired.act(game, moves)
            actions.append(paired.options)
            for name in modes:
                choice = paired.options[name]
                if choice != original:
                    key = seat, choice
                    changes[name][seat] = key
                    if key not in forks:
                        branch = game.clone()
                        branch.step(choice)
                        forks[key] = _finish(branch, champion)
            game.step(original)
        else:
            game.step(champion.act(game, moves))
    original_winner = _finish(game, champion)
    winners = {name: [forks.get(changes[name].get(i), original_winner) for i in range(4)]
               for name in modes}
    return dict(seed=seed, actions=actions, winners=winners, baseline=original_winner)


def _batch(player: Player, modes: tuple[str, ...], seeds: range) -> list[dict]:
    champion = player.build()
    paired = _PairedBot(champion.weights, PRESETS[modes[0]])
    return [rotations(seed, paired, champion, modes) for seed in seeds]


def tournament(pool: Executor, player: Player, modes: tuple[str, ...], seed: int,
               games: int, path: Path) -> dict:
    if games < 4 or games % 4:
        raise ValueError("Expected complete seat rotations")
    start = perf_counter()
    stop = seed + games // 4
    tasks = [pool.submit(_batch, player, modes, range(i, min(i + 2, stop)))
             for i in range(seed, stop, 2)]
    boards = []
    for task in tasks:
        boards.extend(task.result())
        if len(boards) % 10 == 0 or len(boards) == games // 4:
            save_json(dict(boards=boards), path)
            print("Completed", len(boards) * 4, "of", games, flush=True)
    elapsed = perf_counter() - start
    rows = {}
    for name in modes:
        outcomes = [b["winners"][name] for b in boards]
        wins = sum(w == i for board in outcomes for i, w in enumerate(board))
        draws = sum(board.count(None) for board in outcomes)
        low, high = wilson(wins, games)
        row = dict(seats=games, wins=wins, rate=wins / games, low=low, high=high)
        changed = [sum(b["actions"][i][name] != b["actions"][i]["original"]
                       for b in boards) for i in range(3)]
        rows[name] = dict(field=["candidate"] + ["champion"] * 3, seed=seed, games=games,
                          table=dict(candidate=row), draws=draws, changed=changed,
                          seconds=elapsed)
    return rows


def select(rows: dict) -> str:
    if rows.keys() != PRESETS.keys():
        raise ValueError("Incomplete screen")
    for name, preset in PRESETS.items():
        result = rows[name]
        timing = result["latency_ms"]
        row = result["table"]["candidate"]
        if (result["seed"] != SCREEN_SEED or result["games"] != SCREEN_GAMES
                or row["seats"] != SCREEN_GAMES or not 0 <= row["wins"] <= SCREEN_GAMES
                or result["field"] != ["candidate"] + ["champion"] * 3
                or result["search"] != asdict(preset)
                or timing["seed"] != SCREEN_SEED + SCREEN_GAMES or timing["games"] != 20
                or timing["choices"] <= 0 or not 0 < timing["p95"] < float("inf")):
            raise ValueError("Unmatched screen")
    eligible = [name for name in PRESETS if rows[name]["latency_ms"]["p95"] < 50]
    if not eligible:
        return min(PRESETS, key=lambda name: rows[name]["latency_ms"]["p95"])
    return max(eligible, key=lambda name: rows[name]["table"]["candidate"]["wins"])


def passed(report: dict) -> bool:
    name = select(report["screen"])
    return (name == report["selected"] and report["champion"]["seed"] == CONFIRM_SEED
            and not any(report[k].get("player_trades") or report[k].get("mixed")
                        for k in ("champion", "heuristic"))
            and qualifies(report, PRESETS[name]))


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


def screen(output: Path, workers: int) -> None:
    import torch

    torch.set_num_threads(1)
    output.mkdir(exist_ok=False)
    digest = sha256(SOURCE.read_bytes()).hexdigest()
    champion = export(SOURCE, output / "champion.npz")
    if champion.search != BASE:
        raise ValueError("Expected v3a-combined")
    data = torch.load(SOURCE, map_location="cpu", weights_only=True)
    with worker_pool(workers) as pool:
        rows = tournament(pool, champion, tuple(PRESETS), SCREEN_SEED, SCREEN_GAMES,
                          output / "screen.json")
    with worker_pool(1) as pool:
        for name, row in rows.items():
            row["search"] = asdict(PRESETS[name])
            candidate = output / f"{name}.pt"
            save({**data, "search": row["search"]}, candidate)
            row["latency_ms"] = pool.submit(pinned_latency, candidate,
                                             SCREEN_SEED + SCREEN_GAMES).result()
            print(name, row, flush=True)
    selected = select(rows)
    save_json(dict(champion_sha256=digest, selected=selected, screen=rows,
                   search=asdict(PRESETS[selected])), output / "frozen.json")
    print("Frozen", selected, flush=True)


def confirm(output: Path, workers: int, publish: bool) -> None:
    import torch

    torch.set_num_threads(1)
    report = json.loads((output / "frozen.json").read_text(encoding="utf-8"))
    selected = select(report["screen"])
    if (report["selected"] != selected or report["search"] != asdict(PRESETS[selected])
            or sha256(SOURCE.read_bytes()).hexdigest() != report["champion_sha256"]):
        raise ValueError("Changed settings or champion")
    folder = output / "confirmation"
    folder.mkdir(exist_ok=False)
    data = torch.load(SOURCE, map_location="cpu", weights_only=True)
    candidate = folder / "candidate.pt"
    save({**data, "search": report["search"]}, candidate)
    challenger = export(candidate, folder / "candidate.npz")
    if challenger.search != PRESETS[selected]:
        raise ValueError("Candidate settings changed")
    audit = folder / "audit.json"
    with worker_pool(workers) as pool:
        rows = tournament(pool, replace(challenger, search=BASE), (selected,),
                          CONFIRM_SEED, GAMES, folder / "boards.json")
        report["champion"] = rows[selected]
        print(report["champion"], flush=True)
        save_json(report, audit)
        players = dict(candidate=challenger, heuristic=Player())
        report["heuristic"] = match(pool, workers, players, ["candidate"] + ["heuristic"] * 3,
                                    GAMES, CONFIRM_SEED)
        save_json(report, audit)
    with worker_pool(1) as pool:
        report["latency_ms"] = pool.submit(pinned_latency, candidate, CONFIRM_SEED + GAMES).result()
    if sha256(SOURCE.read_bytes()).hexdigest() != report["champion_sha256"]:
        raise ValueError("Champion changed during evaluation")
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

