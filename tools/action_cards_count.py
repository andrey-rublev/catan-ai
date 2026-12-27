"""Count real opportunities in four-Hard games, resuming at game boundaries."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from catan.engine import DevCard, Game, Phase, actions as A
from catan.rl import native
from catan.rl.endgame import tactic
from catan.rl.portable import PortableBot
from catan.rl.trading import TradeBot, room_moves

BASE = 2_830_000_000_000
OUT = ROOT / "runs/action_cards"
HARD = ROOT / "checkpoints/v11a-offers/hard.npz"
CARDS = {"Knight": DevCard.KNIGHT, "Monopoly": DevCard.MONOPOLY}


@lru_cache(None)
def hard(seat: int) -> TradeBot:
    bot = PortableBot(HARD).trader
    if not native.ready(bot.planner) or not hasattr(bot.negotiator, "observe"):
        raise RuntimeError("Requires native v11a-offers")
    return bot


def save(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def count(seed: int) -> None:
    game = Game.new(4, seed=seed, player_trades=True)
    bought = [{name: [] for name in CARDS} for _ in range(4)]
    stats = {key: Counter() for key in (*CARDS, "Either")}
    turns = {key: set() for key in stats}
    eligible = {key: set() for key in stats}
    main = set()
    while not game.is_over:
        s, p, moves = game.state, game.current_player, room_moves(game)
        action = moves[0] if len(moves) == 1 else hard(p).act(game, moves)
        turn = s.turn
        if s.phase == Phase.MAIN and s.pending_offer is None:
            main.add(turn)
            held = []
            if A.KNIGHT in moves:
                held.append("Knight")
            if A.MONOPOLY in moves:
                held.append("Monopoly")
            if held:
                legacy = [a for a in moves if a < A.ACTION_SPACE_SIZE]
                free = action < A.OFFER and tactic(s.public_view(p), legacy) is None
                for key in [*held, "Either"]:
                    turns[key].add(turn)
                    stats[key]["decisions"] += 1
                    if free:
                        eligible[key].add(turn)
                        stats[key]["eligible"] += 1
        if action == A.BUY_DEV:
            for name, card in CARDS.items():
                if s.dev_deck[-1] == card:
                    bought[p][name].append(turn)
                    for key in (name, "Either"):
                        stats[key]["bought"] += 1
        if action == A.KNIGHT or A.MONOPOLY <= action < A.PLENTY:
            name = "Knight" if action == A.KNIGHT else "Monopoly"
            wait = (turn - bought[p][name].pop(0)) // 4 - 1
            assert wait >= 0
            for key in (name, "Either"):
                stats[key]["played"] += 1
                stats[key]["main_plays"] += int(s.phase == Phase.MAIN)
                stats[key]["wait"] += wait
                stats[key]["delayed"] += int(wait > 0)
        game.step(action)
    for key, row in stats.items():
        row.update(main=len(main), turns=len(turns[key]), chances=len(eligible[key]), seats=4)
        for p in range(4):
            left = sum(len(bought[p][k]) for k in CARDS if key in (k, "Either"))
            row.update(left=left, holders=int(left > 0))
        assert row["bought"] == row["left"] + row["played"]
    save(OUT / "count" / f"{seed}.json", stats)


def summarize(paths: list[Path]) -> dict:
    rows = [json.loads(path.read_text()) for path in paths]
    indices = np.random.default_rng(BASE + 300_000).integers(len(rows), size=(10000, len(rows)))
    report = {}
    for key in rows[0]:
        def totals(metric: str) -> np.ndarray:
            x = np.array([row[key].get(metric, 0) for row in rows])
            return np.r_[x.sum(), x[indices].sum(axis=1)]

        report[key] = {}
        for by, fields in (("seats", "turns decisions eligible chances bought played main_plays left holders"),
                           ("main", "turns"), ("played", "wait delayed"), ("turns", "main_plays"),
                           ("bought", "played")):
            for field in fields.split():
                n, d = totals(field), totals(by)
                rate = n[d > 0] / d[d > 0]
                report[key][field + "/" + by] = [int(n[0]), int(d[0]), *np.round(
                    [rate[0], *np.percentile(rate[1:], [2.5, 97.5])], 5).tolist()] if len(rate) > 1 else None
    return report


def main() -> None:
    folder = OUT / "count"
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"{seed}.json" for seed in range(BASE, BASE + 60)]
    with ProcessPoolExecutor(6) as pool:
        pending = [pool.submit(count, int(path.stem)) for path in paths if not path.exists()]
        for i, task in enumerate(as_completed(pending), 1):
            task.result()
            if i % 10 == 0:
                print(i, "games completed", flush=True)
    report = summarize(paths)
    save(OUT / "count.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
