"""Observe unchanged Hard games. Rescore only completed finals on the same random streams."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
from random import Random
import sys
from time import perf_counter
from unittest.mock import patch

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from catan.engine import Game, Phase, PublicView, actions as A
from catan.rl import native, strong_futures as future, turn_plans as turns
from catan.rl.portable import PortableBot
from catan.rl.search import SearchBot, determinize
from catan.rl.trading import room_moves

BASE = 2_840_000_000_000
OUT = ROOT / "runs/strong_futures"
HARD = ROOT / "checkpoints/v11a-offers/hard.npz"
GAMES = range(BASE, BASE + 60)


def save(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


class Observe:
    """Record Hard's own evaluations, without changing the returned scores or advancing its RNG."""
    original = staticmethod(turns.evaluate)

    def __init__(self) -> None:
        self.rounds = []

    def __call__(self, bot: SearchBot, view: PublicView, arms: list, worlds: int,
                 rng: Random, end: int) -> np.ndarray:
        state = rng.getstate()
        scores = self.original(bot, view, arms, worlds, rng, end)
        self.rounds.append((arms, scores, state, rng.getstate()))
        return scores

    def compare(self, bot: SearchBot, view: PublicView, action: int) -> tuple[bool, bool]:
        arms, scores, before, after = self.rounds[-1]
        prefix = [rows[:, [old.index(a) for a in arms]] for old, rows, _, _ in self.rounds[:-1]]
        usual = future.select(bot, np.concatenate([*prefix, scores]))
        assert future.first(arms[usual]) == action
        rng = Random(future.STREAM)
        rng.setstate(before)
        strong = future.evaluate(bot, view, arms, len(scores), rng)
        assert rng.getstate() == after
        new = future.select(bot, np.concatenate([*prefix, strong]))
        return new != usual, future.first(arms[new]) != action


def predict(bot: SearchBot, view: PublicView) -> tuple[list[int], list[int]]:
    """Predict both complete turns from the same observation, before any offers."""
    sim = determinize(view, Random(future.STREAM + 4 * view.turn + view.player))
    weak = []
    while not sim.is_over and sim.state.turn == view.turn:
        move = bot.fast.choose(sim.state.public_view(sim.current_player), sim.legal_actions())
        if move == A.END_TURN:
            break
        weak.append(move)
        sim.step(move)
    return weak, list(future.replies(bot, [view])[0])


def count(seed: int) -> None:
    start = perf_counter()
    game = Game.new(4, seed=seed, player_trades=True)
    bots = [PortableBot(HARD).trader for _ in range(4)]
    if not native.ready(bots[0].planner) or not hasattr(bots[0].negotiator, "observe"):
        raise RuntimeError("Requires native v11a-offers")
    stats = Counter(seats=4)
    changed = set()
    probe = Observe()
    turn = None
    with patch.object(turns, "evaluate", probe):
        while not game.is_over:
            s, p, moves = game.state, game.current_player, room_moves(game)
            bot = bots[p].planner
            if s.phase == Phase.MAIN and turn != s.turn:
                turn = s.turn
                weak, strong = predict(bot, s.public_view(p))
                actual = []
            probe.rounds.clear()
            action = moves[0] if len(moves) == 1 else bots[p].act(game, moves)
            if probe.rounds and action < A.OFFER and len(probe.rounds[-1][0]) <= 3:
                plan, move = probe.compare(bot, s.public_view(p), action)
                stats.update(finals=1, plans=int(plan), moves=int(move))
                if move:
                    changed.add(turn)
            # A completed exchange counts. Refusals and cancelled offers have no effect.
            if turn == s.turn and (action < A.ACTION_SPACE_SIZE or action >= A.CONFIRM):
                if action != A.END_TURN:
                    actual.append(action)
            game.step(action)
            if turn is not None and (s.turn != turn or game.is_over):
                a, b = (int(sorted(pred) != sorted(actual)) for pred in (weak, strong))
                stats.update(main=1, weak=a, strong=b, gap=a-b)
                if not any(m >= A.CONFIRM for m in actual):
                    stats.update(no_deal=1, weak_plain=a, strong_plain=b, gap_plain=a-b)
                turn = None
    stats["distinct"] = len(changed)
    save(OUT / "count" / f"{seed}.json", dict(seed=seed, stats=stats, seconds=perf_counter()-start))


def summarize() -> dict:
    rows = [json.loads((OUT / "count" / f"{seed}.json").read_text()) for seed in GAMES]
    ids = np.random.default_rng(BASE + 300_000).integers(len(rows), size=(10000, len(rows)))
    counts = {key: np.array([row["stats"].get(key, 0) for row in rows])
              for key in set().union(*(row["stats"] for row in rows))}
    result = {"totals": {key: int(x.sum()) for key, x in counts.items()}}
    for denom, keys in (("seats", ("moves", "plans", "distinct", "finals")),
                        ("finals", ("moves", "plans")), ("main", ("weak", "strong", "gap")),
                        ("no_deal", ("weak_plain", "strong_plain", "gap_plain"))):
        d = counts[denom]
        for key in keys:
            x = counts[key]
            draws = x[ids].sum(1) / d[ids].sum(1)
            result[f"{key}/{denom}"] = [float(x.sum()/d.sum()), *np.percentile(draws, [2.5, 97.5]).tolist()]
    result["passed"] = result["moves/seats"][0] >= 1 and result["gap/main"][1] > 0
    return result


def main() -> None:
    folder = OUT / "count"
    folder.mkdir(parents=True, exist_ok=True)
    missing = [seed for seed in GAMES if not (folder / f"{seed}.json").exists()]
    with ProcessPoolExecutor(6) as pool:
        jobs = [pool.submit(count, seed) for seed in missing]
        for i, job in enumerate(as_completed(jobs), len(GAMES) - len(missing) + 1):
            job.result()
            print(i, "games saved", flush=True)
    report = summarize()
    save(OUT / "count.json", report)
    print(report)


if __name__ == "__main__":
    main()
