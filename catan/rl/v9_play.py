"""Serving-scale v7 search with the released selective negotiation decisions."""
from concurrent.futures import Executor
from pathlib import Path
from time import perf_counter

import numpy as np

from catan.engine import Game, actions as A
from .encode import encode
from .league import Player
from .trading import TradeBot, room_moves
from .tree import Choice
from .v6_play import outcomes
from .v7_play import search
from .v8_policy import build


def decide(bot: TradeBot, game: Game, moves: list[int]) -> tuple[Choice, float | None, bool]:
    """Non-forced room action. Never label an offer using the discarded fallback."""
    legacy = [m for m in moves if m < A.ACTION_SPACE_SIZE]
    if len(legacy) > 1:
        row, root = search(bot.planner, game, legacy, scale=1)
        if len(legacy) == len(moves):
            return row, root, True
        view = game.state.public_view(game.current_player)
        action = bot.negotiator.propose(view, moves, row.action)
        if action == row.action:
            return row, root, True
    else:
        # Pending offer or a single ordinary action plus possible proposals.
        action = bot.act(game, moves)
        view = game.state.public_view(game.current_player)
    # An all-masked log_softmax would be undefined even with zero CE weight.
    mask = np.ones(A.ACTION_SPACE_SIZE, bool)
    target = np.zeros(A.ACTION_SPACE_SIZE, np.float32)
    return Choice(action, encode(view).flat(), mask, target), None, False


def shard(path: Path, player: Player, seeds: range) -> tuple[int, int, int, int]:
    bot = build(player, None)
    rows, roots, searched, labels = [], [], [], []
    negotiations = 0
    for seed in seeds:
        game = Game.new(seed=seed, player_trades=True)
        seats = []
        while not game.is_over:
            moves = room_moves(game)
            if len(moves) == 1:
                game.step(moves[0])
                continue
            row, root, use = decide(bot, game, moves)
            seats.append(game.current_player)
            rows.append(row)
            roots.append(-1. if root is None else root)
            searched.append(use)
            negotiations += int(row.action >= A.OFFER)
            game.step(row.action)
        points = [game.state.visible_vp(p) for p in range(4)]
        labels.append(outcomes(np.asarray(seats), game.winner, points))
    wins, margins = zip(*labels)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, obs=np.asarray([r.x for r in rows], np.float16),
                            mask=np.packbits([r.mask for r in rows], axis=1),
                            target=np.stack([r.target for r in rows]), searched=searched,
                            root=np.asarray(roots, np.float32), outcome=np.concatenate(wins),
                            margin=np.concatenate(margins))
    tmp.replace(path)
    return len(rows), sum(searched), sum(r >= 0 for r in roots), negotiations


def generate(pool: Executor, folder: Path, player: Player, seed: int, games: int,
             workers: int) -> dict:
    start = perf_counter()
    folder.mkdir(parents=True, exist_ok=True)
    size = max(1, min(8, games // workers))
    jobs = [pool.submit(shard, folder / f"{i:06}.npz", player,
                        range(seed+i, seed+min(i+size, games))) for i in range(0, games, size)]
    counts, searched, scored, trades = map(sum, zip(*(job.result() for job in jobs)))
    seconds = perf_counter()-start
    return dict(games=games, decisions=counts, searched=searched, scored=scored,
                negotiations=trades, play_seconds=seconds, decisions_per_second=counts/seconds)
