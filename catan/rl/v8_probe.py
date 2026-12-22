"""Paired action sensitivity and full-game parity on frozen champion trajectories."""
from collections import Counter
from pathlib import Path

from catan.engine import Game, Phase, actions as A
from .league import Player, export
from .trading import room_moves
from .train import worker_pool
from .v7 import save_json
from .v8_policy import PLAN, SCALES, SOURCE, build

OUT = Path("runs/v8-probe")
START = 1_200_000_000_000


def probe(player: Player, seed: int) -> Counter:
    champion, tuned = build(player, None), build(player, {})
    variants = {k: [build(player, {k: x}) for x in (-1, 1)] for k in SCALES}
    counts = Counter()
    game = Game.new(seed=seed, player_trades=True)
    while not game.is_over:
        moves = room_moves(game)
        before = game.state.rng.getstate()
        move = champion.act(game, moves)
        if tuned.act(game, moves) != move:
            raise AssertionError((seed, counts, move))
        counts["actions"] += 1
        if len(moves) > 1:
            counts["decisions"] += 1
            pending = game.state.pending_offer is not None
            offer = not pending and max(moves) >= A.OFFER
            opening = game.state.phase == Phase.SETUP_SETTLEMENT
            fallback = (champion.planner.act(game, [i for i in moves if i < A.OFFER])
                        if offer else None)
            view = game.state.public_view(game.current_player)
            for k, bots in variants.items():
                if k in PLAN:
                    if pending or (opening and k not in ("draft_weight", "temperature")):
                        continue
                    if k == "draft_weight" and not opening:
                        continue
                    choices = [b.act(game, moves) for b in bots]
                elif k in ("floor", "retry", "income", "dev", "road"):
                    if not offer:
                        continue
                    choices = [b.negotiator.propose(view, moves, fallback) for b in bots]
                else:
                    if not pending:
                        continue
                    choices = [b.negotiator.respond(view, moves) for b in bots]
                counts[k + "_seen"] += 1
                counts[k + "_minus"] += choices[0] != move
                counts[k + "_plus"] += choices[1] != move
                counts[k] += choices[0] != choices[1]
        if before != game.state.rng.getstate():
            raise AssertionError("Changed live entropy")
        game.step(move)
    return counts


def main() -> None:
    import torch
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    player = export(SOURCE, OUT / "champion.npz")
    counts = Counter()
    with worker_pool(6) as pool:
        jobs = [pool.submit(probe, player, START + i) for i in range(12)]
        for i, job in enumerate(jobs, 1):
            counts.update(job.result())
            save_json(dict(games=i, seed=START, **counts), OUT / "probe.json")
            print(i, counts, flush=True)


if __name__ == "__main__":
    main()
