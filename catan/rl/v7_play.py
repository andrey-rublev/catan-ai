"""Public-view teachers and a paired, fixed-position sampling experiment."""
from collections import defaultdict
from concurrent.futures import Executor
from dataclasses import replace
from pathlib import Path
from random import Random
from time import perf_counter, process_time

import numpy as np

from catan.engine import Game, Phase
from .draft import opening_scores
from .encode import TO_ENGINE, decision
from .endgame import tactic
from .league import Player, export
from .rollout import predict
from .search import SearchBot
from .train import save_json, worker_pool
from .tree import Choice
from .v6_play import _bot, outcomes
from .v6_search import ALWAYS, _opening, _rollout, choose, distribution


def search(bot: SearchBot, game: Game, moves: list[int], scale: int,
           temperature: float = .045, openings: int | None = None) -> tuple[Choice, float | None]:
    """Reuse v6 rankings. Remove the action selection bonus from the winning Q."""
    p, cfg = game.current_player, bot.config
    view = game.state.public_view(p)
    if view.phase in (Phase.SETUP_ROAD, Phase.ROBBER, Phase.FREE_ROAD, Phase.DISCARD):
        return choose(bot, game, moves, True, temperature), None
    x, mask = decision(game)
    order = TO_ENGINE[p]
    action = tactic(view, moves)
    if action is not None:
        return Choice(action, x, mask, (order == action).astype(np.float32)), None
    logits, _ = predict(bot.weights, x[None], mask[None])
    prob = np.exp(logits[0] - logits.max())
    prior = dict(zip(order, (prob / prob.sum()).tolist()))
    seed = cfg.seed + 100 * view.turn + view.setup_index * 4 + p
    if view.phase == Phase.SETUP_SETTLEMENT:
        # Balanced forecasts have a fixed 12-path schedule per table. Repeat
        # whole schedules so the pairing and the deterministic shortlist survive.
        options, scores = _opening(bot, view, moves, Random(seed), prior)
        repeats = scale if openings is None else openings
        for i in range(1, repeats):
            _, extra = _opening(bot, view, moves, Random(f"{seed}:{i}"), prior)
            scores += extra
        scores /= repeats
        action = options[int(scores.argmax())]
        bonus = .008 * opening_scores(view, moves, prior)[moves.index(action)]
    else:
        teacher = SearchBot(bot.weights, replace(cfg, samples=cfg.samples * scale))
        options, scores = _rollout(teacher, view, moves, Random(seed), prior)
        action = options[int(scores.argmax())]
        bonus = cfg.prior * (prior[action] + .5 * (action == bot.fast.choose(view, moves)))
        if len(options) == 1:  # exact win, no policy bonus
            bonus = 0.
    value = float(np.clip(scores.max() - bonus, 0., 1.))
    return Choice(action, x, mask, distribution(p, options, scores, temperature)), value


def _shard(path: Path, player: Player, seeds: range, fraction: float,
           scale: int, openings: int) -> tuple[int, int, int]:
    bot = _bot(player)
    rows, roots, searched, labels = [], [], [], []
    for seed in seeds:
        game = Game.new(seed=seed)
        rng = Random(f"v7-search:{seed}")
        seats = []
        while not game.is_over:
            moves = game.legal_actions()
            if len(moves) == 1:
                game.step(moves[0])
                continue
            use = game.state.phase in ALWAYS or rng.random() < fraction
            if use:
                row, value = search(bot, game, moves, scale, openings=openings)
            else:
                row, value = choose(bot, game, moves, False), None
            rows.append(row)
            roots.append(-1. if value is None else value)
            searched.append(use)
            seats.append(game.current_player)
            game.step(row.action)
        points = [game.state.victory_points(i) for i in range(4)]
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
    return len(rows), sum(searched), sum(v >= 0 for v in roots)


def generate(pool: Executor, folder: Path, player: Player, seed: int, games: int,
             workers: int, fraction: float, scale: int, openings: int) -> dict:
    start = perf_counter()
    folder.mkdir(parents=True, exist_ok=True)
    size = max(1, min(8, games // workers))
    jobs = [pool.submit(_shard, folder / f"{i:06}.npz", player,
                        range(seed+i, seed+min(i+size, games)), fraction, scale, openings)
            for i in range(0, games, size)]
    counts, searched, scored = zip(*(job.result() for job in jobs))
    seconds = perf_counter() - start
    return dict(games=games, decisions=sum(counts), searched=sum(searched),
                scored=sum(scored), play_seconds=seconds, decisions_per_second=sum(counts)/seconds)


def _probe(player: Player, seed: int) -> dict:
    bot = _bot(player)
    other = SearchBot(bot.weights, bot.config, seed=8934171)
    game = Game.new(seed=seed)
    counts = defaultdict(lambda: np.zeros(4))
    while not game.is_over:
        moves = game.legal_actions()
        if len(moves) == 1:
            game.step(moves[0])
            continue
        for scale in (1, 2, 4):
            start = process_time()
            a, root = search(bot, game, moves, scale)
            b, _ = search(other, game, moves, scale)
            elapsed = process_time() - start
            if scale == 1:
                move = a.action
                if move != bot.act(game, moves):
                    raise AssertionError("Serving mismatch")
            if a.action not in moves or b.action not in moves:
                raise AssertionError("Illegal search action")
            kind = ("fixed" if root is None else
                    "opening" if game.state.phase == Phase.SETUP_SETTLEMENT else "rollout")
            for name in ("all", kind):
                counts[f"{scale}-{name}"] += (1, a.action == b.action, elapsed,
                                              abs(a.target - b.target).sum() / 2)
        game.step(move)
    return dict(counts)


def benchmark() -> None:
    import torch
    torch.set_num_threads(1)
    out = Path("runs/v7-diagnosis")
    out.mkdir(exist_ok=True)
    player = export(Path("checkpoints/v3a-combined/best.pt"), out / "base.npz")
    print(player.search, flush=True)
    totals = defaultdict(lambda: np.zeros(4))
    with worker_pool(2) as pool:
        jobs = [pool.submit(_probe, player, 690_000_000_000 + i) for i in range(6)]
        for job in jobs:
            for k, v in job.result().items():
                totals[k] += v
            report = {k: dict(n=int(n), same=int(a), agreement=a/n, cpu_ms=500*s/n, tv=t/n)
                      for k, (n, a, s, t) in totals.items()}
            save_json(report, out / "stability.json")
            print(report, flush=True)


if __name__ == "__main__":
    benchmark()
