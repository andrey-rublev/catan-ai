"""Can the policy learn the first moves of large-budget turn plans, and does that help the Hard AI?

This tests the idea behind rl_v11 before any PC time is spent on it. Fixed before the first judged position:
  * Teacher: v7a-trader's choice, replaced by the first move of the ``large`` turn plan when that clearly leads.
  * Two students see the same labels. ``head`` refits only the policy layers. ``full`` is a separate copy of the
    whole network used only to rank main-phase moves. Neither changes the value network that judges positions.
  * Judging: fresh games. Each bot plays its own whole turn (no player trades) from the same positions, then
    HeuristicBots continue on shared fresh worlds, scored by the unchanged value network.
  * PRIMARY: the student with the lower validation loss, with the ``fast`` budget, against today's Hard AI
    (``fast`` with the old policy). It passes if the gain has a 95% interval, clustered by game, above zero.

    .venv\\Scripts\\python.exe tools/turn_teacher_probe.py collect --games 400
    .venv\\Scripts\\python.exe tools/turn_teacher_probe.py fit
    .venv\\Scripts\\python.exe tools/turn_teacher_probe.py judge --games 120
"""
import argparse
from concurrent.futures import as_completed
from functools import lru_cache
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

from catan.engine import ACTION_SPACE_SIZE, Game, Phase, actions as A
from catan.rl.encode import TO_ENGINE, encode
from catan.rl.search import SearchBot
from catan.rl.trading import room_moves
from catan.rl.train import worker_pool
from catan.rl.turn_plans import better_plan, evaluate
from turn_plan_match import BASE, build
from turn_plan_probe import Turn

OUT = ROOT / "runs" / "turn_teacher"
STUDENTS = ("head", "full")


def options(game: Game) -> list[int]:
    """The planner's non-forced main-phase choices, or nothing."""
    if game.state.phase != Phase.MAIN or game.state.pending_offer is not None:
        return []
    legal = [i for i in room_moves(game) if i < ACTION_SPACE_SIZE]
    return legal if len(legal) > 1 else []


@lru_cache(None)
def planner(name: str, student: str = "") -> SearchBot:
    source = build(name).planner
    bot = SearchBot(source.weights, source.config)
    if student:
        with np.load(OUT / f"{student}.npz") as data:
            bot.main_policy = dict(data)
    return bot


def collect(seed: int, out: Path) -> tuple[int, float]:
    start, path = perf_counter(), out / f"{seed}.npz"
    if path.exists():
        return seed, 0.
    actor, plain, teacher = build("fast"), planner("hard"), planner("large")
    actor.planner.cache.clear()
    game, rows = Game.new(4, seed=seed, player_trades=True), []
    while not game.is_over:
        legal = options(game)
        if legal:
            p = game.current_player
            view, order = game.state.public_view(p), list(TO_ENGINE[p])
            usual = plain.act(game, legal)
            plan = better_plan(teacher, view, usual, Random(f"teacher {seed} {len(rows)}"))
            best = usual if plan is None else (*plan, A.END_TURN)[0]
            mask = np.zeros(ACTION_SPACE_SIZE, bool)
            mask[legal] = True
            rows.append((encode(view).flat().astype(np.float16), mask[order], order.index(best), order.index(usual)))
        moves = room_moves(game)
        game.step(moves[0] if len(moves) == 1 else actor.act(game, moves))
    obs, mask, best, usual = map(np.array, zip(*rows))
    part = path.with_suffix(".part")
    with part.open("wb") as file:
        np.savez_compressed(file, obs=obs, mask=mask, best=best, usual=usual)
    part.replace(path)
    return seed, perf_counter() - start


def fit(kind: str, folder: Path, epochs: int, lr: float) -> dict:
    import torch
    from catan.rl.model import load_model
    torch.manual_seed(11)
    files = sorted(folder.glob("*.npz"))
    cut = len(files) - max(1, len(files) // 8)

    def read(paths: list[Path]) -> list:
        parts = [np.load(p) for p in paths]
        return [torch.from_numpy(np.concatenate([p[k] for p in parts])) for k in ("obs", "mask", "best", "usual")]

    train, held = read(files[:cut]), read(files[cut:])
    model = load_model(ROOT / "checkpoints" / BASE / "best.pt")
    params = [p for name, p in model.named_parameters()
              if kind == "full" or name.split(".")[0] in ("policy", "site", "context")]
    model.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)

    @torch.no_grad()
    def check() -> dict:
        logits = torch.cat([model(o.float(), m)[0] for o, m in zip(held[0].split(2048), held[1].split(2048))])
        best, moved = held[2], held[2] != held[3]
        rank = (logits > logits.gather(1, best[:, None])).sum(1)
        return dict(loss=float(torch.nn.functional.cross_entropy(logits, best)),
                    top1=float((rank < 1).float().mean()), top3=float((rank < 3).float().mean()),
                    moved=float(moved.float().mean()), moved_top3=float((rank[moved] < 3).float().mean()))

    history = [check()]
    saved, best_loss = model.cpu_weights(), history[0]["loss"]
    steps = epochs * (len(train[0]) // 256)
    optimizer = torch.optim.Adam(params, lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for _ in range(epochs):
        for rows in torch.randperm(len(train[0])).split(256)[:len(train[0]) // 256]:
            logits, _ = model(train[0][rows].float(), train[1][rows])
            optimizer.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(logits, train[2][rows]).backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
        history.append(check())
        print(kind, len(history) - 1, json.dumps(history[-1]), flush=True)
        if history[-1]["loss"] < best_loss:
            saved, best_loss = model.cpu_weights(), history[-1]["loss"]
    np.savez(OUT / f"{kind}.npz", **saved)
    return dict(train=len(train[0]), held=len(held[0]), before=history[0],
                after=min(history, key=lambda h: h["loss"]))


def judge(seed: int, rate: float, worlds: int) -> dict:
    actor, base = build("fast"), planner("hard")
    actor.planner.cache.clear()
    arms = [("fast", ""), *(("fast", s) for s in STUDENTS), ("hard", ""), *(("hard", s) for s in STUDENTS), ("large", "")]
    game, rng = Game.new(4, seed=seed, player_trades=True), Random(f"turn-teacher:{seed}")
    rows, last = [], -1
    while not game.is_over:
        s = game.state
        if s.turn != last and options(game):
            last = s.turn
            if rng.random() < rate:
                value = evaluate(base, s.public_view(game.current_player), [Turn(planner(*a)) for a in arms],
                                 worlds, Random(rng.getrandbits(128)), s.turn + 4).mean(0)
                rows.append((value - value[0]).tolist())
        moves = room_moves(game)
        game.step(moves[0] if len(moves) == 1 else actor.act(game, moves))
    return dict(seed=seed, arms=["/".join(filter(None, a)) for a in arms], rows=rows)


def report(games: list[dict], primary: str) -> dict:
    games = [g for g in games if g["rows"]]
    sums = np.array([np.sum(g["rows"], 0) for g in games])
    counts, names = np.array([len(g["rows"]) for g in games]), games[0]["arms"]
    mean, n = sums.sum(0) / counts.sum(), len(games)
    error = 1.96 * (n / (n - 1) * ((sums - counts[:, None] * mean) ** 2).sum(0)) ** .5 / counts.sum()
    gains = {a: dict(points_per_100_turns=round(1e4 * m, 1), ci95=round(1e4 * e, 1))
             for a, m, e in zip(names, mean, error)}
    i = names.index(f"fast/{primary}")
    return dict(games=n, positions=int(counts.sum()), against="fast", gains=gains, primary=names[i],
                passed=bool(mean[i] > error[i]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("collect", "fit", "judge"))
    parser.add_argument("--kind", choices=STUDENTS, help="fit one student; the default fits both")
    parser.add_argument("--games", type=int, default=400)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--rate", type=float, default=.12)
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    data = OUT / "games"
    data.mkdir(parents=True, exist_ok=True)
    if args.step == "fit":
        for kind in (args.kind,) if args.kind else STUDENTS:
            result = fit(kind, data, args.epochs, args.lr)
            (OUT / f"{kind}.json").write_text(json.dumps(result, indent=1))
            print(json.dumps(result, indent=1))
        return
    collecting = args.step == "collect"
    seed = args.seed or (2_460_000_000_000 if collecting else 2_461_000_000_000)
    path, done = OUT / "judge.jsonl", []
    if not collecting and path.exists():
        done = [json.loads(x) for x in path.read_text().splitlines()]
    seen = {g["seed"] for g in done}
    with worker_pool(args.workers) as pool:
        jobs = [pool.submit(collect, s, data) if collecting else pool.submit(judge, s, args.rate, args.worlds)
                for s in range(seed, seed + args.games) if s not in seen]
        for job in as_completed(jobs):
            if collecting:
                print(*job.result(), flush=True)
            else:
                done.append(job.result())
                with path.open("a") as file:
                    file.write(json.dumps(done[-1]) + "\n")
    if not collecting:
        loss = {k: json.loads((OUT / f"{k}.json").read_text())["after"]["loss"] for k in STUDENTS}
        result = report(done, min(loss, key=loss.get))
        (OUT / "result.json").write_text(json.dumps(result, indent=1))
        print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
