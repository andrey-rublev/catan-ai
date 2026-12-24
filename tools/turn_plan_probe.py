"""Does choosing a whole turn at once beat the Hard AI's action-by-action turn?

Fixed before the first full run:
  * Positions: first non-forced main-phase decision of a turn in Hard self-play, trades on, kept at random.
  * Every arm takes its turn without player trades, then HeuristicBots continue, on shared worlds and dice.
  * Plans are screened with the champion's own evaluator (one round, then the network). The winner is
    rescored on fresh worlds with that evaluator, and by separate playouts to the end of the game.
  * PRIMARY: deviate only when the plan leads by over 2 standard errors in the final screen. The probe
    passes if the playout gain has a 95% interval, clustered by game, entirely above zero.
  * "more" is the champion with four times its samples: it separates planning from plain extra search.

    .venv\\Scripts\\python.exe tools/turn_plan_probe.py --games 128 --out runs/turn_plans/probe.jsonl
"""
import argparse
from concurrent.futures import as_completed
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from catan.engine import ACTION_SPACE_SIZE, Game, Phase, actions as A
from catan.rl.portable import PortableBot
from catan.rl.search import SearchBot
from catan.rl.trading import room_moves
from catan.rl.train import worker_pool
from catan.rl.turn_plans import MAX_PLANS, evaluate, plans

BASE = "v7a-trader"  # The model without turn plans that docs/turn_plans.md measures against.
FOREVER = 10 ** 9


@lru_cache(None)
def bots():
    trader = PortableBot(ROOT / "checkpoints" / BASE / "hard.npz").trader
    base = trader.planner
    return trader, base, SearchBot(base.weights, replace(base.config, samples=4 * base.config.samples))


class Turn:
    """A bot's own turn. Its choice depends only on its view, so repeat views are looked up."""

    def __init__(self, bot: SearchBot):
        self.bot, self.known, self.first = bot, {}, None

    def __call__(self, sim: Game) -> None:
        p, turn = sim.current_player, sim.state.turn
        while not sim.is_over and sim.state.turn == turn and sim.current_player == p:
            view = sim.state.public_view(p)
            move = self.known.get(view)
            if move is None:
                move = self.known[view] = self.bot.act(sim, sim.legal_actions())
            if self.first is None:
                self.first = move
            sim.step(move)


def lead(rows: np.ndarray) -> tuple[float, float]:
    """Paired mean and standard error of column 1 over column 0."""
    d = rows[:, 1] - rows[:, 0]
    return float(d.mean()), float(d.std(ddof=1) / len(d) ** .5)


def probe(view, rng: Random, playouts: int) -> dict:
    _, base, large = bots()
    champion, more = Turn(base), Turn(large)
    options = plans(view)
    end = view.turn + 4
    left = options
    for worlds, keep in ((8, 16), (32, 4)):
        if len(left) > keep:
            means = evaluate(base, view, left, worlds, rng, end).mean(0)
            left = [left[i] for i in np.argsort(-means, kind="stable")[:keep]]
    final = evaluate(base, view, [champion, *left], 128, rng, end)
    best = 1 + int(final[:, 1:].mean(0).argmax())
    plan = left[best - 1]
    screen = lead(final[:, [0, best]])
    arms = [champion, plan, more]
    fresh = evaluate(base, view, arms, 256, rng, end)
    truth = evaluate(base, view, arms, playouts, rng, FOREVER)
    return dict(plans=len(options), plan=plan, first=champion.first, vp=view.my_vp, turn=view.turn,
                screen=screen, fresh=lead(fresh), truth=lead(truth), base=float(truth[:, 0].mean()),
                more_fresh=lead(fresh[:, [0, 2]]), more_truth=lead(truth[:, [0, 2]]))


def run(seed: int, rate: float, playouts: int) -> dict:
    trader, *_ = bots()
    game, rng = Game.new(4, seed=seed, player_trades=True), Random(f"turn-plans:{seed}")
    rows, turns, last, start = [], 0, -1, perf_counter()
    while not game.is_over:
        moves, s = room_moves(game), game.state
        if s.phase == Phase.MAIN and s.pending_offer is None and s.turn != last:
            last = s.turn
            if any(m < ACTION_SPACE_SIZE and m != A.END_TURN for m in moves):
                turns += 1
                if rng.random() < rate:
                    rows.append(probe(s.public_view(game.current_player), Random(rng.getrandbits(128)), playouts))
        game.step(moves[0] if len(moves) == 1 else trader.act(game, moves))
    return dict(seed=seed, turns=turns, seconds=round(perf_counter() - start, 1), rows=rows)


def report(games: list[dict]) -> dict:
    """Gains in win points per seat and game: mean per turn times turns per seat, clustered by game."""
    rows = [(g["seed"], r) for g in games for r in g["rows"]]
    turns = sum(g["turns"] for g in games) / len(games) / 4
    out = dict(games=len(games), positions=len(rows), turns_per_seat=round(turns, 2),
               median_plans=float(np.median([r["plans"] for _, r in rows])),
               capped=sum(r["plans"] >= MAX_PLANS for _, r in rows))

    def cluster(value) -> dict:
        sums = {}
        for seed, r in rows:
            a = sums.setdefault(seed, [0., 0])
            a[0] += value(r)
            a[1] += 1
        x = np.array(list(sums.values()))
        mean = x[:, 0].sum() / x[:, 1].sum()
        n = len(x)
        se = (n / (n - 1) * ((x[:, 0] - mean * x[:, 1]) ** 2).sum()) ** .5 / x[:, 1].sum()
        return dict(per_turn=round(float(100 * mean), 3), per_game=round(float(100 * mean * turns), 2),
                    ci95=round(float(196 * se * turns), 2))

    rules = {"reliable": lambda r: r["screen"][0] > 2 * r["screen"][1] and r["screen"][0] > 0,
             "always": lambda r: True}
    for name, rule in rules.items():
        out[name] = dict(
            deviates=round(float(sum(rule(r) and r["fresh"] != [0., 0.] for _, r in rows) / len(rows)), 3),
            **{k: cluster(lambda r: r[k][0] if rule(r) else 0.) for k in ("screen", "fresh", "truth")})
    out["more"] = {k: cluster(lambda r: r["more_" + k][0]) for k in ("fresh", "truth")}
    best = out["reliable"]["truth"]
    out["passed"] = bool(best["per_game"] - best["ci95"] > 0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=int, default=128)
    parser.add_argument("--rate", type=float, default=.12)
    parser.add_argument("--playouts", type=int, default=400)
    parser.add_argument("--seed", type=int, default=2_400_000_000_000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    games = [json.loads(x) for x in args.out.read_text().splitlines()] if args.out.exists() else []
    seen = {g["seed"] for g in games}
    with worker_pool(args.workers) as pool, args.out.open("a") as out:
        jobs = [pool.submit(run, args.seed + i, args.rate, args.playouts)
                for i in range(args.games) if args.seed + i not in seen]
        for job in as_completed(jobs):
            games.append(json.loads(json.dumps(job.result())))
            out.write(json.dumps(games[-1]) + "\n")
            out.flush()
            print(len(games), games[-1]["seed"], len(games[-1]["rows"]), games[-1]["seconds"], flush=True)
    print(json.dumps(report(games), indent=1))


if __name__ == "__main__":
    main()
