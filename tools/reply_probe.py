"""Does Hard answer other players' offers well? It compares six dealt worlds with and without the exchange, which is few.

Four Hard AIs play. A quarter of the replies that could be acceptances are judged again on many other worlds, and then with each budget below.
Offline gains have failed to predict matches here (docs/side_moves.md), so this only shows whether a match is worth playing.

    .venv\\Scripts\\python.exe tools/reply_probe.py --games 24
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

import value_refit as refit
from catan.engine import Game, actions as A
from catan.rl import native
from catan.rl.trade_search_value import paired
from catan.rl.trading import room_moves
from expert_adaptive import hard

OUT = ROOT / "runs" / "replies"
SEED = 2_790_000_000_000
BUDGETS = (6, 24, 96)
JUDGE, BATCH = 192, 96
SHARE = .25  # of the replies, to save time


def estimate(bot, view, worlds: int, salt: int) -> tuple[float, float]:
    """Our and the owner's gain, on worlds that ``salt`` makes different from those of the reply itself."""
    config = bot.config
    rows = []
    for k in range(0, worlds, BATCH):
        bot.config = replace(config, seed=config.seed + salt * 1_000_003 + k)
        rows.append(paired(bot, view, min(BATCH, worlds))[view.turn_player])
    bot.config = config
    return tuple(np.mean(rows, 0).tolist())


def probe(seed: int, _: None = None) -> dict:
    game, rows, rng = Game.new(4, seed=seed, player_trades=True), [], Random(seed)
    while not game.is_over:
        moves, p = room_moves(game), game.current_player
        move = moves[0] if len(moves) == 1 else hard(p).act(game, moves)
        view = game.state.public_view(p)
        policy = hard(p).negotiator.policy
        if A.ACCEPT in moves and len(moves) > 1 and view.visible_vp[view.turn_player] < policy.limit and rng.random() < SHARE:
            planner = hard(p).planner
            risk = policy.risk + policy.danger * max(0, view.visible_vp[view.turn_player] - view.my_vp)
            row = dict(judge=estimate(planner, view, JUDGE, 1), risk=risk, margin=policy.margin, played=int(move == A.ACCEPT), arms={})
            for worlds in BUDGETS:
                start = perf_counter()
                row["arms"][worlds] = estimate(planner, view, worlds, 2 + worlds)
                row.setdefault("ms", {})[worlds] = 1000 * (perf_counter() - start)
            rows.append(row)
        game.step(move)
    return dict(seed=seed, rows=rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=int, default=24)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    if native._LIB is None:
        raise SystemExit("Run python -m catan.rl.native first")
    OUT.mkdir(parents=True, exist_ok=True)
    done = refit.spread(range(SEED, SEED + args.games), args.workers, OUT / "probe.jsonl", probe, None)
    rows = [r for g in done for r in g["rows"]]
    truth, rival = np.array([r["judge"] for r in rows]).T
    risk, margin = (np.array([r[k] for r in rows]) for k in ("risk", "margin"))
    played = np.array([r["played"] for r in rows], bool)
    games = len(done)

    def show(name, accept):
        # Win points per game and player, by the judge. Our own gain already counts what the exchange does for the owner.
        print(f"{name:26s} accepts {accept.mean():6.1%}  gain {100 * truth[accept].sum() / games / 4 / SHARE:+.3f}"
              f"  wrong side {(accept & (truth < 0)).sum() / max(1, accept.sum()):5.1%}")

    print(json.dumps(dict(games=games, replies=len(rows), judged_positive=float((truth > 0).mean()))))
    show("played", played)
    show("best possible", truth > 0)
    show("today's rule, judge", truth > margin + risk * np.maximum(0, rival))
    for worlds in BUDGETS:
        gain, other = np.array([r["arms"][str(worlds)] if str(worlds) in r["arms"] else r["arms"][worlds] for r in rows]).T
        ms = [r["ms"].get(worlds, r["ms"].get(str(worlds))) for r in rows]
        show(f"{worlds} worlds, today's rule", gain > margin + risk * np.maximum(0, other))
        for bar in (.012, .006, .003, 0.):
            show(f"{worlds} worlds, gain > {bar}", gain > bar)
        print(f"   {np.median(ms):.1f} ms median, {np.quantile(ms, .95):.1f} p95")


if __name__ == "__main__":
    main()
