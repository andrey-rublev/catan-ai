"""One independent engine per rotation, sharing deterministic decisions within a board."""
from concurrent.futures import Executor
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from catan.bots import HeuristicBot
from catan.engine import Game, actions as A
from .evaluate import wilson
from .league import Player
from .trading import room_moves
from .v7 import _read, save_json
from .v8_policy import build

PAIRS = tuple(combinations(range(4), 2))
SINGLES = tuple(combinations(range(4), 1))


def board(player: Player, seed: int, point: dict | None, opponent: dict | None,
          heuristic: bool) -> list[int | None]:
    focal = build(player, point)
    rival = HeuristicBot() if heuristic else build(player, opponent)
    seats = PAIRS if opponent is not None else SINGLES
    cache = {}
    winners = []
    for team in seats:
        game = Game.new(seed=seed, player_trades=True)
        while not game.is_over:
            moves = room_moves(game)
            move = moves[0]
            if len(moves) > 1:
                p = game.current_player
                bot = focal if p in team else rival
                key = bot, game.state.public_view(p), tuple(moves)
                if key not in cache:
                    cache[key] = bot.act(game, moves)
                move = cache[key]
            game.step(move)
        winners.append(game.winner)
    return winners


def match(pool: Executor, player: Player, seed: int, boards: int,
          point: dict | None, opponent: dict | None = None, heuristic: bool = False,
          *, journal: Path | None = None) -> dict:
    if boards < 1 or heuristic and opponent is not None:
        raise ValueError("Invalid field")
    start = perf_counter()
    teams = PAIRS if opponent is not None else SINGLES
    # Commit an ordered prefix irrespective of process completion order. On
    # restart only uncommitted boards can be replayed, on their original seeds.
    field = dict(seed=seed, boards=boards, point=point, opponent=opponent, heuristic=heuristic)
    rows, previous = [], 0.
    if journal and journal.exists():
        data = _read(journal)
        if data["field"] != field or len(data["winners"]) > boards:
            raise ValueError("Changed confirmation field")
        rows, previous = data["winners"], data["seconds"]
    jobs = [pool.submit(board, player, seed + i, point, opponent, heuristic)
            for i in range(len(rows), boards)]
    for job in jobs:
        rows.append(job.result())
        if journal and (len(rows) % 64 == 0 or len(rows) == boards):
            save_json(dict(field=field, winners=rows, seconds=previous + perf_counter()-start),
                      journal)
    results = [sum(w in t for w, t in zip(row, teams, strict=True)) for row in rows]
    n, wins = boards * len(teams), sum(results)
    low, high = wilson(wins, n)
    return dict(seed=seed, games=n, wins=wins, draws=sum(row.count(None) for row in rows),
                rate=wins/n, low=low, high=high, seconds=previous + perf_counter()-start,
                opponent="minus" if opponent is not None else "heuristic" if heuristic else "v6a-trader",
                winners=rows)


def timing(player: Player, point: dict, seed: int, games: int = 20) -> dict:
    from .serving import _pin

    _pin()
    bot, medium = build(player, point), HeuristicBot()
    calls = {"trade": [], "build": []}
    start = perf_counter()
    for i in range(games):
        game = Game.new(seed=seed + i, player_trades=True)
        while not game.is_over:
            moves = room_moves(game)
            if game.current_player != i % 4:
                action = medium.act(game, moves)
            else:
                t = perf_counter()
                action = bot.act(game, moves)
                ms = (perf_counter() - t) * 1000
                if len(moves) > 1:
                    if max(moves) >= A.OFFER:
                        calls["trade"].append(ms)
                    if game.state.pending_offer is None:
                        calls["build"].append(ms)
            game.step(action)
    return dict(seed=seed, games=games, seconds=perf_counter()-start,
                **{k: dict(n=len(v), p95=float(np.percentile(v, 95)) if v else None)
                   for k, v in calls.items()})


def benchmark() -> None:
    import torch
    from .league import export
    from .train import worker_pool
    from .v8_policy import SOURCE, SCALES
    from .v8_probe import START, OUT

    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    player = export(SOURCE, OUT / "bench.npz")
    results = []
    with worker_pool(6) as pool:
        for i in range(3):
            rng = np.random.default_rng(41 + i)
            plus = {k: float(rng.choice([-1, 1])) for k in SCALES}
            minus = {k: -v for k, v in plus.items()}
            row = match(pool, player, START + 100 + i * 18, 18, plus, minus)
            results.append(dict(plus=plus, **row))
            print(row, flush=True)
            save_json(dict(matches=results), OUT / "speed.json")
    with worker_pool(1) as pool:
        times = [pool.submit(timing, player, p, START + 300 + 20 * j).result()
                 for j, p in enumerate(({}, {"worlds": 2, "close_gap": 2, "prior": -2}))]
    print(times, flush=True)
    save_json(dict(matches=results, timing=times), OUT / "speed.json")


if __name__ == "__main__":
    benchmark()
