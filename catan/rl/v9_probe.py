"""Whole-game, trades-on audit of the released selective trader."""
from pathlib import Path
from time import perf_counter

import numpy as np

from catan.engine import Game, actions as A
from .encode import encode
from .league import Player, export
from .trading import room_moves
from .train import worker_pool
from .v7 import _digest, save_json
from .v8_policy import DIGEST, SOURCE, build

OUT = Path("runs/v9-probe")
FIT, TEST, REFIT, BOOT = (1_400_000_000_000 + i * 1_000_000 for i in range(4))
TRAINING = range(FIT, FIT + 384)
HELD = range(TEST, TEST + 192)


def kind(game: Game, moves: list[int]) -> str:
    if game.state.pending_offer is not None:
        return "confirm" if A.CANCEL in moves else "reply"
    return "offer" if max(moves) >= A.OFFER else "ordinary"


def trace(player: Player, seed: int) -> None:
    path = OUT / f"{seed}.npz"
    if path.exists():
        return
    bot = build(player, None)
    game = Game.new(seed=seed, player_trades=True)
    obs, seats, kinds, actions, queried = [], [], [], [], []
    while not game.is_over:
        moves = room_moves(game)
        action = bot.act(game, moves)
        if len(moves) > 1:
            p = game.current_player
            view = game.state.public_view(p)
            seats.append(p)
            obs.append(encode(view).flat())
            kinds.append(kind(game, moves))
            queried.append(kinds[-1] == "confirm" or
                           (kinds[-1] == "reply" and view.visible_vp[view.turn_player] < 8))
            actions.append(action)
        game.step(action)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, obs=obs, kind=kinds, actions=actions, queried=queried,
                            win=np.asarray(seats) == game.winner)
    tmp.replace(path)


def collect() -> None:
    import torch
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    if _digest(SOURCE) != DIGEST:
        raise ValueError("Unexpected champion")
    player = export(SOURCE, OUT / "base.npz")
    seeds = [*TRAINING, *HELD]
    start = perf_counter()
    with worker_pool(6) as pool:
        jobs = [pool.submit(trace, player, s) for s in seeds]
        for i, job in enumerate(jobs, 1):
            job.result()
            if i % 24 == 0:
                print(i, perf_counter()-start, flush=True)
    if not (OUT / "speed.json").exists():
        save_json(dict(seconds=perf_counter()-start, games=len(seeds)), OUT / "speed.json")


if __name__ == "__main__":
    collect()
