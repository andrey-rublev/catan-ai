"""Play one bot against three copies of each opponent style, trades on, and log how games end.

Every field uses the same boards with the measured bot in all four seats. Games are appended to
<out>/<bot>.jsonl, so an interrupted run resumes. --bot heuristic gives a matched control.
--opening lets another bot place the measured seat's setup pieces, to separate opening from play.

    .venv\\Scripts\\python.exe tools/weak_spots.py --boards 300 --out runs/weak_spots
"""
import argparse
from concurrent.futures import as_completed
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from catan.bots import STYLES, HeuristicBot
from catan.bots.heuristic import PIPS
from catan.engine import ActionType as K, Game, Phase, decode
from catan.rl.evaluate import wilson
from catan.rl.portable import PortableBot
from catan.rl.trader_install_config import HARD_ORDER
from catan.rl.trading import room_moves
from catan.rl.train import worker_pool

FIELDS = ("heuristic", *STYLES)


@lru_cache(None)
def build(name: str):
    if name == "hard":
        return PortableBot(ROOT / "checkpoints" / HARD_ORDER[0] / "hard.npz").trader
    return STYLES[name]() if name in STYLES else HeuristicBot()


def income(state, seat: int) -> tuple[int, int, list[int], dict[int, int]]:
    """Pips, pips under the robber, pips by resource and cards by dice number."""
    total, blocked, by_resource, by_roll = 0, 0, [0] * 5, {}
    for v, owner in enumerate(state.owners):
        if owner != seat:
            continue
        for tile in state.board.vertex_tiles[v]:
            number, level = state.board.numbers[tile], state.buildings[v]
            if not number:
                continue
            pips = level * PIPS[number]
            total += pips
            blocked += pips * (tile == state.robber)
            by_resource[state.board.resources[tile]] += pips
            by_roll[number] = by_roll.get(number, 0) + level
    return total, blocked, by_resource, by_roll


def play(bot: str, setup: str, field: str, seed: int, seat: int) -> dict:
    me, them, opener = build(bot), build(field), build(setup)
    game = Game.new(4, seed=seed, player_trades=True)
    s, opening = game.state, None
    luck = blocked = rolls = trades = robbed = 0
    while not game.is_over:
        moves = room_moves(game)
        p = game.current_player
        actor = them if p != seat else opener if s.phase <= Phase.SETUP_ROAD else me
        move = moves[0] if len(moves) == 1 else actor.act(game, moves)
        kind, _, victim = decode(move)
        before = income(s, seat) if kind == K.ROLL else None
        if kind == K.ROLL and opening is None:
            opening = [income(s, q)[:3:2] for q in range(4)]
        robbed += kind in (K.MOVE_ROBBER, K.PLAY_KNIGHT) and victim == seat
        last = s.last_trade
        game.step(move)
        if s.last_trade is not last and s.last_trade and seat in s.last_trade[1:3]:
            trades += 1
        if before:
            rolls += 1
            luck += before[3].get(s.dice_roll, 0) - before[0] / 36
            blocked += before[1] / 36
    mine, others = opening[seat], [o for q, o in enumerate(opening) if q != seat]
    w = game.winner
    return dict(
        field=field, seed=seed, seat=seat, won=w == seat, turns=s.turn,
        vp=s.victory_points(seat), best_rival=max(s.victory_points(q) for q in range(4) if q != seat),
        open_pips=mine[0], open_kinds=sum(x > 0 for x in mine[1]), open_mix=mine[1],
        rival_pips=max(o[0] for o in others), luck=round(luck, 2), blocked=round(blocked, 2),
        rolls=rolls, robbed=robbed, trades=trades, winner_road=s.longest_road == w,
        winner_army=s.largest_army == w, my_road=s.longest_road == seat,
        my_army=s.largest_army == seat, my_cities=sum(
            o == seat and b == 2 for o, b in zip(s.owners, s.buildings)),
        my_settlements=sum(o == seat and b == 1 for o, b in zip(s.owners, s.buildings)))


def batch(bot: str, setup: str, jobs: list[tuple[str, int, int]]) -> list[dict]:
    return [play(bot, setup, *job) for job in jobs]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bot", choices=("hard", "heuristic"), default="hard")
    parser.add_argument("--opening", choices=("hard", "heuristic"), help="defaults to --bot")
    parser.add_argument("--fields", default=",".join(FIELDS))
    parser.add_argument("--boards", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2_300_000_000_000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fields = args.fields.split(",")
    if set(fields) - set(FIELDS):
        parser.error(f"fields must be among {FIELDS}")
    args.out.mkdir(parents=True, exist_ok=True)
    setup = args.opening or args.bot
    label = args.bot if setup == args.bot else f"{args.bot}-{setup}-opening"
    path = args.out / f"{label}.jsonl"
    done = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    seen = {(g["field"], g["seed"], g["seat"]) for g in done}
    jobs = [(f, args.seed + b, seat) for b in range(args.boards) for f in fields
            for seat in range(4) if (f, args.seed + b, seat) not in seen]
    start = perf_counter()
    with worker_pool(args.workers) as pool, path.open("a") as out:
        tasks = [pool.submit(batch, args.bot, setup, jobs[i:i + 12]) for i in range(0, len(jobs), 12)]
        for task in as_completed(tasks):
            rows = task.result()
            out.write("".join(json.dumps(r) + "\n" for r in rows))
            out.flush()
            done += rows
    print(f"{label}: {len(jobs)} new games in {perf_counter() - start:.0f} s")
    for f in fields:
        games = [g for g in done if g["field"] == f]
        wins = sum(g["won"] for g in games)
        low, high = wilson(wins, len(games))
        print(f"{f:10} {wins:5}/{len(games):5} {wins / len(games):6.1%}  [{low:.1%}, {high:.1%}]")


if __name__ == "__main__":
    main()
