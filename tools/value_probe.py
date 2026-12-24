"""How wrong is the Hard AI's value network, and would a better one choose better turns?

This tests the idea behind rl_v11 before any PC time is spent on it. Fixed before the first judged position:
  * Positions: the first non-forced main-phase decision of a turn in fresh Hard AI games (v7a-turns, trades on),
    kept at random. Only the acting seat's public view is used. Hidden cards are dealt afresh for every playout.
  * Leaves: from each position the Hard AI plays its own turn and HeuristicBots play one round. That is where the
    search asks the network for a value. Its answer is compared with playouts to the end by four trading Hard AIs
    (v7a-trader, no turn plans) and by four HeuristicBots. Playout noise is subtracted from every squared error.
  * Ranking: the Hard AI's own turn against the four best other turns. HeuristicBot playouts in half A choose a
    turn, half B scores it. The halves share nothing, so the score is not inflated by choosing.
  * PRIMARY: leave the Hard AI's turn only when the best turn leads by over 1 standard error in half A. There is
    room if half B's gain is at least 20 win points per 100 turns, with a 95% interval, by game, above zero.
  * "evaluator" makes the same choice with 128 worlds of the present evaluator: it separates a better network from
    plain extra sampling.

    .venv\\Scripts\\python.exe tools/value_probe.py --games 110
"""
import argparse
from concurrent.futures import as_completed
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

from catan.engine import Game
from catan.rl.encode import encode
from catan.rl.rollout import predict_values
from catan.rl.search import determinize
from catan.rl.trading import room_moves
from catan.rl.train import worker_pool
from catan.rl.turn_plans import _reach, _shortlist, evaluate
from turn_plan_match import build
from turn_plan_probe import FOREVER, Turn
from turn_teacher_probe import options, planner

ROOM = 20.  # win points per 100 turns


def hard_wins(view, games: int, rng: Random) -> int:
    """Wins for the viewing seat when four trading Hard AIs finish the game."""
    bot, wins = build("hard"), 0
    bot.planner.cache.clear()
    for _ in range(games):
        sim = determinize(view, rng)
        sim.state.player_trades = True
        while not sim.is_over:
            moves = room_moves(sim)
            sim.step(moves[0] if len(moves) == 1 else bot.act(sim, moves))
        wins += sim.winner == view.player
    return wins


def leaf(view, rng: Random, hard: int, heuristic: int) -> dict | None:
    base, p = planner("hard"), view.player
    sim = determinize(view, rng)
    Turn(planner("fast"))(sim)
    base._advance(sim, p, view.turn + 4, Random(rng.getrandbits(128)))
    if sim.is_over:
        return None
    at = sim.state.public_view(p)
    wins = 0
    for _ in range(heuristic):
        end = determinize(at, rng)
        base._advance(end, p, FOREVER, Random(rng.getrandbits(128)))
        wins += end.winner == p
    rivals = [i for i in range(4) if i != p]
    return dict(value=float(predict_values(base.weights, encode(at).flat()[None])[0]), hard=[hard_wins(at, hard, rng), hard],
                heuristic=[wins, heuristic], turn=at.turn, vp=at.my_vp, cards=sum(at.resources),
                rival=max(at.visible_vp[i] for i in rivals),
                race=at.longest_road is None and max(at.road_lengths) >= 4 or at.largest_army is None and max(at.knights) >= 2)


def ranking(view, rng: Random, playouts: int) -> dict:
    base, fast = planner("hard"), planner("fast")
    today, end = Turn(fast), view.turn + 4
    left = _shortlist(base, view, _reach(view, fast.config.plan_limit), fast.config.plan_keep)
    if len(left) > 4:
        means = evaluate(base, view, left, 24, rng, end).mean(0)
        left = [left[i] for i in np.argsort(-means, kind="stable")[:4]]
    arms = [today, *left]
    out = {}
    for name, worlds, until in (("evaluator", 128, end), ("a", playouts, FOREVER), ("b", playouts, FOREVER)):
        gain = evaluate(base, view, arms, worlds, rng, until)
        gain = gain[:, 1:] - gain[:, :1]
        out[name] = [gain.mean(0).tolist(), (gain.std(0, ddof=1) / worlds ** .5).tolist()]
    return out


def run(seed: int, rate: float, hard: int, heuristic: int, playouts: int) -> dict:
    start, actor = perf_counter(), build("fast")
    actor.planner.cache.clear()
    game, rng = Game.new(4, seed=seed, player_trades=True), Random(f"value-probe:{seed}")
    rows, last = [], -1
    while not game.is_over:
        s = game.state
        if s.turn != last and options(game):
            last = s.turn
            if rng.random() < rate:
                view, own = s.public_view(game.current_player), Random(rng.getrandbits(128))
                rows.append(dict(leaf=leaf(view, own, hard, heuristic), rank=ranking(view, own, playouts)))
        moves = room_moves(game)
        game.step(moves[0] if len(moves) == 1 else actor.act(game, moves))
    return dict(seed=seed, seconds=round(perf_counter() - start, 1), rows=rows)


def clustered(values, seeds) -> list[float]:
    """Mean and 95% half-width, by game."""
    values, seeds = np.asarray(values, float), np.asarray(seeds)
    mean, (_, group) = values.mean(), np.unique(seeds, return_inverse=True)
    n = group.max() + 1
    if n < 2:
        return [float(mean), float("nan")]
    sums = np.bincount(group, values - mean)
    return [float(mean), float(1.96 * (n / (n - 1) * (sums ** 2).sum()) ** .5 / len(values))]


def pick(gain, error, errors: float) -> int | None:
    """The leading other turn, or None to keep the Hard AI's own."""
    best = int(np.argmax(gain))
    return best if gain[best] > max(0., errors * error[best]) else None


def report_leaves(rows: list[tuple[int, dict]]) -> dict:
    seeds = np.array([s for s, _ in rows])
    col = {k: np.array([r[k] for _, r in rows], float) for k in ("value", "turn", "vp", "rival", "cards", "race")}
    (hard, n), (heur, m) = (np.array([r[k] for _, r in rows], float).T for k in ("hard", "heuristic"))
    hard, heur, value = hard / n, heur / m, col["value"]
    noise = hard * (1 - hard) / (n - 1)  # Unbiased variance of the playout average.
    net = (value - hard) ** 2 - noise
    other = (heur - hard) ** 2 - noise - heur * (1 - heur) / (m - 1)

    def line(keep) -> dict:
        error, width = clustered(net[keep], seeds[keep])
        return dict(leaves=int(keep.sum()), network=round(100 * value[keep].mean(), 1), hard=round(100 * hard[keep].mean(), 1),
                    bias=[round(100 * x, 1) for x in clustered((value - hard)[keep], seeds[keep])],
                    mse=[round(error, 5), round(width, 5)], rms_points=round(100 * max(error, 0) ** .5, 1))

    # How much of the heuristic playouts' disagreement with the network do Hard AI games confirm?
    def slopes(at) -> np.ndarray:
        x = np.stack((np.ones(len(at)), value[at], (heur - value)[at]), 1)
        return np.linalg.lstsq(x, hard[at], rcond=None)[0]

    rng, games = np.random.default_rng(0), [np.flatnonzero(seeds == s) for s in np.unique(seeds)]
    boot = np.array([slopes(np.concatenate([games[i] for i in rng.integers(len(games), size=len(games))]))
                     for _ in range(1000)])
    fit, low, high = slopes(np.arange(len(rows))), *np.percentile(boot, (2.5, 97.5), 0)
    turn, vp = col["turn"], col["vp"]
    groups = {"all": turn >= 0, "turn < 24": turn < 24, "turn 24-47": (turn >= 24) & (turn < 48), "turn 48+": turn >= 48,
              "own points 2-4": vp < 5, "own points 5-7": (vp >= 5) & (vp < 8), "own points 8+": vp >= 8,
              "rival at 8+": col["rival"] >= 8, "award race open": col["race"] > 0,
              "cards 0-3": col["cards"] < 4, "cards 4-7": (col["cards"] >= 4) & (col["cards"] < 8), "cards 8+": col["cards"] >= 8}
    return dict(groups={k: line(g) for k, g in groups.items() if g.sum() > 1},
                heuristic_mse=[round(x, 5) for x in clustered(other, seeds)],
                network_minus_heuristic_mse=[round(x, 5) for x in clustered(net - other, seeds)],
                hard_fit={k: [round(float(x), 3) for x in v] for k, v in
                          zip(("constant", "network", "heuristic_minus_network"), zip(fit, low, high))})


def report_ranking(rows: list[tuple[int, dict]]) -> dict:
    seeds = [s for s, _ in rows]

    def rule(source: str, errors: float) -> dict:
        picks = [pick(*r[source], errors) for _, r in rows]
        gain = [0. if i is None else r["b"][0][i] for i, (_, r) in zip(picks, rows)]
        mean, width = clustered(gain, seeds)
        return dict(changes=round(float(np.mean([i is not None and any(r["b"][0]) for i, (_, r) in zip(picks, rows)])), 3),
                    points_per_100_turns=round(1e4 * mean, 1), ci95=round(1e4 * width, 1))

    out = dict(positions=len(rows), primary=rule("a", 1.),
               **{f"playouts, {e:g} errors": rule("a", e) for e in (0., 2.)},
               **{f"evaluator, {e:g} errors": rule("evaluator", e) for e in (0., 1., 2.)})
    v, a, b = (np.concatenate([r[k][0] for _, r in rows]) for k in ("evaluator", "a", "b"))
    noise = float(np.mean(np.concatenate([r["evaluator"][1] for _, r in rows]) ** 2))
    # Products across the independent halves have no playout noise in their mean.
    out["plan_gaps"] = dict(true_rms_points=round(100 * max(float((a * b).mean()), 0) ** .5, 2),
                            evaluator_error_rms_points=round(100 * max(float(((a - v) * (b - v)).mean()) - noise, 0) ** .5, 2),
                            truth_per_evaluator_point=round(float(((a + b) / 2 * v).sum() / (v * v).sum()), 3))
    best = out["primary"]
    out["room"] = bool(best["points_per_100_turns"] >= ROOM and best["points_per_100_turns"] > best["ci95"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=int, default=110)
    parser.add_argument("--seed", type=int, default=2_470_000_000_000)
    parser.add_argument("--rate", type=float, default=.15)
    parser.add_argument("--hard", type=int, default=8, help="Hard AI playouts per leaf")
    parser.add_argument("--heuristic", type=int, default=400, help="HeuristicBot playouts per leaf")
    parser.add_argument("--playouts", type=int, default=600, help="playouts per turn in each half")
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "value_probe" / "games.jsonl")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    games = [json.loads(x) for x in args.out.read_text().splitlines()] if args.out.exists() else []
    seen = {g["seed"] for g in games}
    with worker_pool(args.workers) as pool, args.out.open("a") as out:
        jobs = [pool.submit(run, s, args.rate, args.hard, args.heuristic, args.playouts)
                for s in range(args.seed, args.seed + args.games) if s not in seen]
        for job in as_completed(jobs):
            games.append(job.result())
            out.write(json.dumps(games[-1]) + "\n")
            out.flush()
            print(len(games), games[-1]["seed"], len(games[-1]["rows"]), games[-1]["seconds"], flush=True)
    games.sort(key=lambda g: g["seed"])
    rows = [(g["seed"], r) for g in games for r in g["rows"]]
    result = dict(games=len(games), leaves=report_leaves([(s, r["leaf"]) for s, r in rows if r["leaf"]]),
                  ranking=report_ranking([(s, r["rank"]) for s, r in rows]))
    args.out.with_name("result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
