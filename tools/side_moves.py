"""Does v11a-turns gain from comparing robber targets and discards by rollouts?

Today a formula without a network places the robber, and a discard is the first pick of a network's move ranking. Since
v11a-turns that ranking comes from the value network, which never learned to rank moves. Both take almost no time.

Fixed before the first position:
  * offline: on every robber and discard decision of fresh v11a-turns games, each arm names a move. Moves are rescored
    with v11a-turns' own values on 64 fresh worlds against today's choice. Per phase, the arm with the largest gain
    is kept if its whole 95% interval (by game) is above zero. ``fast`` is the only search arm that may serve Hard, so
    ``large`` only shows what more time would add and is never chosen.
  * match: one seat with the kept arms against three v11a-turns, 600 fresh boards x 4 seats. It goes to the release gate
    if it wins at least 26.5% and the 95% Wilson interval lies above 25%.
  * Offline uses the values to judge themselves, so only the match can show strength.

    .venv\\Scripts\\python.exe tools/side_moves.py offline --games 70
    .venv\\Scripts\\python.exe tools/side_moves.py match --robber fast --discard fast --boards 600
"""
import argparse
from dataclasses import replace
from functools import lru_cache, partial
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np

import value_refit as refit
from catan.engine import Game, Phase
from catan.rl.encode import TO_ENGINE, encode
from catan.rl.rollout import predict
from catan.rl.search import SearchBot
from catan.rl.side_moves import PHASES, _step, better_move
from catan.rl.trading import room_moves
from catan.rl.turn_plans import evaluate
from deep_turns import BUDGETS, trader
from value_probe import clustered

OUT = ROOT / "runs" / "side_moves"
SEEDS = dict(offline=2_570_000_000_000, match=2_571_000_000_000)
WORLDS = 64
ARMS = {Phase.ROBBER: ("fast", "large"), Phase.DISCARD: ("fast", "large", "first", "heuristic")}


@lru_cache(None)
def searcher(budget: str) -> SearchBot:
    planner = trader("fast").planner
    bot = SearchBot(planner.main_policy, replace(planner.config, **BUDGETS[budget]))
    bot.use_values(planner.weights)
    return bot


def pick(arm: str, view, moves: list[int], choice: int, rng: Random) -> int:
    if arm in BUDGETS:
        return better_move(searcher(arm), view, moves, choice, rng)
    if arm == "heuristic":
        return searcher("fast").fast.choose(view, moves)
    order = TO_ENGINE[view.player]  # "first": the ranking of the network that ranks main-phase moves
    mask = np.zeros(len(order), dtype=bool)
    mask[moves] = True
    logits, _ = predict(searcher("fast").main_policy, encode(view).flat()[None], mask[order][None])
    return int(order[int(np.where(mask[order], logits[0], -np.inf).argmax())])


def offline(seed: int) -> dict:
    """[phase, {arm: [gain, ms, changed]}] for every robber and discard decision of one game."""
    actor, rows, count = trader("fast"), [], 0
    actor.cache.clear()
    game = Game.new(4, seed=seed, player_trades=True)
    while not game.is_over:
        moves = room_moves(game)
        choice = moves[0] if len(moves) == 1 else actor.act(game, moves)
        phase = game.state.phase
        if phase in PHASES and len(moves) > 1:
            count += 1
            view, picks = game.state.public_view(game.current_player), {}
            for i, arm in enumerate(ARMS[phase]):
                start = perf_counter()
                move = pick(arm, view, moves, choice, Random(1000 * count + i))
                picks[arm] = move, 1000 * (perf_counter() - start)
            others, value = sorted({m for m, _ in picks.values()} - {choice}), {choice: 0.}
            if others:
                out = evaluate(searcher("fast"), view, [partial(_step, m) for m in (choice, *others)], WORLDS,
                               Random(f"side-moves:{seed}:{count}"), view.turn + 4 * searcher("fast").config.rounds)
                value.update(zip(others, map(float, (out[:, 1:] - out[:, :1]).mean(0))))
            rows.append([int(phase), {arm: [value[m], ms, m != choice] for arm, (m, ms) in picks.items()}])
        game.step(choice)
    return dict(seed=seed, rows=rows)


def compare(done: list[dict]) -> dict:
    out = dict(games=len(done), unit="win points per 100 decisions, +- 95% by game")
    for phase, arms in ARMS.items():
        rows = [(g["seed"], r) for g in done for kind, r in g["rows"] if kind == phase]
        table = out[phase.name] = dict(decisions=len(rows), per_seat_and_game=len(rows) / len(done) / 4)
        for arm in arms:
            gain, ms, changed = np.array([r[arm] for _, r in rows], float).T
            table[arm] = dict(gain=[round(1e4 * v, 1) for v in clustered(gain, [s for s, _ in rows])],
                              changes=float(changed.mean()), ms_mean=float(ms.mean()),
                              ms_p95=float(np.percentile(ms, 95)))
    return out


def match(seed: int, arms: dict[int, str]) -> dict:
    hard, wins = trader("fast"), []
    hard.cache.clear()
    for seat in range(4):
        game = Game.new(4, seed=seed, player_trades=True)
        while not game.is_over:
            moves = room_moves(game)
            move = moves[0] if len(moves) == 1 else hard.act(game, moves)
            arm = arms.get(int(game.state.phase)) if game.current_player == seat and len(moves) > 1 else None
            if arm:
                view = game.state.public_view(seat)
                move = pick(arm, view, moves, move, Random(f"side:{view.turn}:{seat}:{sum(view.resources)}"))
            game.step(move)
        wins.append(game.winner == seat)
    return dict(seed=seed, rows=wins)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=SEEDS)
    parser.add_argument("--games", type=int, default=70)
    parser.add_argument("--boards", type=int, default=600)
    parser.add_argument("--robber", choices=ARMS[Phase.ROBBER])
    parser.add_argument("--discard", choices=ARMS[Phase.DISCARD])
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    first = SEEDS[args.step]
    if args.step == "offline":
        result = compare(refit.spread(range(first, first + args.games), args.workers, OUT / "offline.jsonl", offline))
    else:
        arms = {int(p): a for p, a in ((Phase.ROBBER, args.robber), (Phase.DISCARD, args.discard)) if a}
        if not arms:
            parser.error("Name an arm for --robber or --discard")
        name = f"match-{args.robber}-{args.discard}"
        done = refit.spread(range(first, first + args.boards), args.workers, OUT / f"{name}.jsonl", match, arms)
        result = dict(robber=args.robber, discard=args.discard, **refit.tally("match", done))
    (OUT / f"{args.step}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
