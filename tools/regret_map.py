"""Resumable blocks for task 71. Run from the repository root with -m."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import sys
from time import time, monotonic, process_time
from typing import Callable

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

from tools.buy_or_wait import Game, move_for, room_moves
from tools.next69 import ROOT, save
from tools.regret_map_moves import HARD, OfferScores, alternative, candidates, pair, player

import numpy as np

SHA = "608982722a0fbde7ce333505cd1e73e9a6b9a7a098ef865f38e50028b0107776"
PILOT = 2_890_000_000_000
FULL = 2_895_000_000_000
DEALS = 4
SLOTS = dict(first=1, second=1, robber=6, knight=3, build=9, road=6,
             answer=12, offer=12, discard=5)


def quotas(i: int) -> dict[str, int]:
    return {name: n // 5 + int((i - offset) % 5 < n % 5)
            for offset, (name, n) in enumerate(SLOTS.items())}


def fingerprint(pilot: bool) -> dict:
    paths = [HARD, HARD.with_suffix(".json"), ROOT / "catan/__init__.py"]
    scripts = ["regret_map", "regret_map_moves", "buy_or_wait", "next69"]
    if not pilot:
        scripts.append("regret_map_analysis")
    paths.extend(ROOT / "tools" / f"{name}.py" for name in scripts)
    for sub in ("rl", "engine", "bots"):
        paths.extend(p for p in (ROOT / "catan" / sub).rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts)
    info = json.loads(HARD.with_suffix(".json").read_bytes())
    if info["source_sha256"] != SHA or info["trade_search"] != "offers3":
        raise RuntimeError("Expected installed v12a-taught")
    return dict(python=sys.version, numpy=np.__version__, inputs={
        p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in sorted(paths)})


def digest(obj: dict) -> str:
    return sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def source(i: int, base: int, deadline: float) -> dict:
    game = Game.new(4, seed=base + i, player_trades=True)
    bots = [player() for _ in range(4)]
    listeners = [OfferScores(bot) for bot in bots]
    counts = {key: [0] * 4 for key in SLOTS}
    pool = {key: [] for key in SLOTS}
    limits = quotas(i)
    index = 0
    while not game.is_over:
        seat = game.current_player
        moves = room_moves(game)
        scores = listeners[seat].options
        scores.clear()
        usual = move_for(game, bots, moves, deadline)
        if len(moves) > 1:
            view = game.state.public_view(seat)
            eligible = candidates(view, moves, usual, scores, bots[seat].planner)
            for kind, allowed in eligible.items():
                counts[kind][seat] += 1
                if limits[kind]:
                    pool[kind].append((index, view, moves, usual, allowed))
        game.step(usual)
        index += 1

    rng = Random(base + 1_000_000 + i)
    # Rank all sampled alternatives before the first continuation. Search
    # weights are shared, but no later trade memories enter the decision.
    planner = player().planner
    chosen = []
    for kind, items in pool.items():
        for idx, view, moves, usual, allowed in rng.sample(items, min(limits[kind], len(items))):
            d = alternative(kind, view, moves, usual, allowed, planner)
            chosen.append((kind, idx, d))

    rows = []
    for k, (kind, idx, d) in enumerate(chosen):
        first = base + 2_000_000 + 256 * i + 4 * DEALS * k
        winners = [pair(d, first + 4 * j, deadline) for j in range(DEALS)]
        rows.append(dict(kind=kind, index=idx, turn=d.view.turn, seat=d.view.player,
                         usual=int(d.usual), other=d.other, first=first, winners=winners))
    return dict(seed=base + i, counts=counts, decisions=rows)


def block(out: Path, i: int, spec: dict, deadline: float) -> None:
    def check() -> None:
        if fingerprint(spec["pilot"]) != spec["environment"] or read(out / "rule.json") != spec:
            raise RuntimeError("Frozen inputs changed between blocks")

    cpu = process_time()
    check()
    data = source(i, spec["base"], deadline)
    check()
    save(out / "blocks" / f"{i:06}.json", dict(lock=digest(spec), **data))
    if spec["pilot"]:
        print(f"Pilot block {i}, PID {os.getpid()}, {process_time() - cpu:.2f} CPU seconds", flush=True)


def collect(out: Path, workers: int, cycles: int, hours: float, pilot: bool,
            run_block: Callable = block, executor: type = ProcessPoolExecutor) -> None:
    start = monotonic()
    spec = dict(environment=fingerprint(pilot), base=PILOT if pilot else FULL, pilot=pilot,
                cycles=cycles, hours=hours, slots=SLOTS, deals=DEALS)
    blocks = out / "blocks"
    blocks.mkdir(parents=True, exist_ok=True)
    rule = out / "rule.json"
    if not rule.exists():
        if any(blocks.glob("*.json")) or (out / "complete.json").exists():
            raise RuntimeError("Missing original input manifest")
        save(rule, spec)
    if read(rule) != spec:
        raise RuntimeError("Frozen inputs changed")
    total = 5 * cycles
    done = out / "complete.json"
    clock = out / "clock.json"
    used = read(clock)["seconds"] if clock.exists() else 0.
    deadline = time() + hours * 3600 - used - (monotonic() - start)
    todo = [i for i in reversed(range(total)) if not (blocks / f"{i:06}.json").exists()]
    if done.exists():
        if todo or read(done) != dict(lock=digest(spec), blocks=total):
            raise RuntimeError("Invalid completion record")
        return

    def tick() -> float:
        elapsed = used + monotonic() - start
        save(clock, dict(seconds=elapsed))
        return elapsed

    pending = set()
    saved = total - len(todo)
    print(f"{saved}/{total} sources already saved", flush=True)
    with executor(max_workers=workers) as pool:
        try:
            while pending or todo:
                while todo and len(pending) < workers:
                    if time() >= deadline:
                        raise TimeoutError("Budget exhausted before the fixed target")
                    pending.add(pool.submit(run_block, out, todo.pop(), spec, deadline))
                finished, pending = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
                elapsed = tick()
                for job in finished:
                    job.result()
                    saved += 1
                    if pilot or saved % 25 == 0:
                        print(f"{saved}/{total} blocks, {elapsed:.2f} active seconds", flush=True)
        except BaseException as exc:
            print(f"Block failure: {exc!r}. Stopping after active workers return.", flush=True)
            raise
        finally:
            for job in pending:
                job.cancel()
            tick()
    if fingerprint(pilot) != spec["environment"] or read(rule) != spec:
        raise RuntimeError("Inputs changed before completion")
    if any(not (blocks / f"{i:06}.json").exists() for i in range(total)):
        raise RuntimeError("Missing block")
    save(done, dict(lock=digest(spec), blocks=total))
    print(f"Complete: {total} blocks in {tick():.2f} active seconds", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--cycles", type=int, default=1, help="Fixed sets of five source games")
    parser.add_argument("--hours", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not (1 <= args.workers <= (5 if args.pilot else 26)
            and 0 < args.hours <= (1.5 if args.pilot else 30)
            and 1 <= args.cycles <= (1 if args.pilot else 200_000)):
        parser.error("Invalid workers, hours or cycle count")
    collect(args.out.resolve(), args.workers, args.cycles, args.hours, args.pilot)


if __name__ == "__main__":
    main()
