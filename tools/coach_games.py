"""Follow whole drawn games with the screen coach and count what it gets wrong.

HeuristicBots play. After every move the table is drawn for one seat and the coach looks twice, as the page does when nothing is
moving. Some moves are missed on purpose, because the page needs a moment for each look, and every game has its own size.

    .venv\\Scripts\\python.exe -u tools/coach_games.py --games 8 --workers 2
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "1"), os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from catan.bots import HeuristicBot
from catan.engine import Game, Phase
from catan.table.belief import Belief
from catan.table.follow import Watch
from catan.table.screen_coach import Unclear, see
from tests.screen.test_coach import screen


def resized(image: np.ndarray, scale: float) -> np.ndarray:
    """Bilinear, like a browser window of another size."""
    h, w = image.shape[:2]
    y, x = (np.clip((np.arange(round(n * scale)) + .5) / scale - .5, 0, n - 1.001) for n in (h, w))
    y0, x0 = y.astype(int), x.astype(int)
    fy, fx = (y - y0)[:, None, None], (x - x0)[None, :, None]
    im = image.astype(np.float32)
    top = im[y0][:, x0] * (1 - fx) + im[y0][:, x0 + 1] * fx
    low = im[y0 + 1][:, x0] * (1 - fx) + im[y0 + 1][:, x0 + 1] * fx
    return (top * (1 - fy) + low * fy + .5).astype(np.uint8)


def wrong(sight, state, me: int, seats: list[int]) -> list[str]:
    """What differs from the real position. The seats of the opening are listed in the order of play."""
    got, back = sight.tracker.state, {seat: i for i, seat in enumerate(seats)}
    mine = state.turn_player == me
    checks = dict(owners=got.owners == [back.get(o, -1) for o in state.owners], roads=got.roads == [back.get(o, -1) for o in state.roads],
                  buildings=got.buildings == state.buildings, robber=got.robber == state.robber,
                  island=got.board.vertex_harbor == state.board.vertex_harbor, hand=sight.hand == state.resources[me],
                  cards=list(sight.tracker.belief.totals()) == [sum(state.resources[s]) for s in seats],
                  knights=got.knights == [state.knights[s] for s in seats], turn=got.turn_player == back[state.turn_player])
    if mine and state.phase in (Phase.PRE_ROLL, Phase.MAIN) and sight.rolled is not None:
        checks["rolled"] = sight.rolled == (state.phase == Phase.MAIN)
    if mine and state.phase in (Phase.PRE_ROLL, Phase.MAIN, Phase.ROBBER):
        checks["robber asked"] = (got.phase == Phase.ROBBER) == (state.phase == Phase.ROBBER)
    if sight.rolled is None and mine:
        checks.pop("robber asked", None)  # It asks whether the viewer has rolled.
    checks["discard asked"] = bool(sight.tracker.now.pending[len(seats) - 1]) == bool(state.phase == Phase.DISCARD and state.pending_discards[me])
    return [name for name, right in checks.items() if not right]


def cards_off(belief: Belief, state, seats: list[int]) -> float:
    """How many of the rivals' cards the guess gets wrong, on average over the possible hands."""
    true = np.array([state.resources[s] for s in seats[:-1]])
    return float(belief.weights @ np.abs(belief.hands[:, :-1] - true).sum((1, 2)) / 2)


def follow(seed: int, most: int, skip: float, trades: bool = False) -> dict:
    rng, bot = Random(f"coach:{seed}"), HeuristicBot(trades=trades)
    game, me, scale = Game.new(4, seed=seed, player_trades=trades), seed % 4, rng.uniform(.85, 1.3)
    watch, before, pair, seven = Watch(), None, (1, 1), [0] * 4
    count, notes, refused, examples = Counter(), Counter(), Counter(), []
    while not game.is_over and count["looks"] < most:
        s = game.state
        old = s.phase
        game.step(bot.choose(s.public_view(game.current_player), game.legal_actions()))
        s = game.state
        if s.phase != Phase.DISCARD:
            seven = [sum(hand) for hand in s.resources]  # The engine takes discards card by card, a screen shows them at once.
        if old == Phase.PRE_ROLL and s.phase != Phase.PRE_ROLL and s.dice_roll:
            first = rng.choice([a for a in range(1, 7) if 1 <= s.dice_roll - a <= 6])
            now = first, s.dice_roll - first
            count["same dice"] += now == pair
            pair = now
        if min(len([o for o in s.owners if o >= 0]) / 8, 1) < 1 or s.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD) or rng.random() < skip or (
                s.phase == Phase.DISCARD and any(p and sum(h) != n for p, h, n in zip(s.pending_discards, s.resources, seven))):
            continue
        image, seats = screen(s, me, dice=pair)
        image = resized(image, scale)
        count["looks"] += 1
        try:
            for _ in range(2):
                before = see(image, before=before, watch=watch)
        except Unclear as why:
            refused[str(why)] += 1
            continue
        notes.update(note.split("'s")[0].split(" part")[0] for note in before.notes if "development" not in note)
        if (rivals := sum(sum(s.resources[q]) for q in seats[:-1])) and before.tracker.start.position:
            blind = Belief.deal([sum(s.resources[q]) for q in seats], {3: s.resources[me]}, list(s.bank), np.random.default_rng(0))
            count["rivals' cards"] += rivals
            count["wrong with memory"] += cards_off(before.tracker.belief, s, seats)
            count["wrong without"] += cards_off(blind, s, seats)
        count["asks whether you rolled"] += before.rolled is None and s.turn_player == me
        count["looks at own turn"] += s.turn_player == me
        if bad := wrong(before, s, me, seats):
            count.update(bad)
            count["looks with a mistake"] += 1
            if len(examples) < 12:
                examples.append(dict(turn=s.turn, phase=s.phase.name, dice=pair, mine=s.turn_player == me, bad=bad))
    return dict(seed=seed, scale=round(scale, 2), count=dict(count), refused=dict(refused), notes=dict(notes), examples=examples)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--first", type=int, default=9000)
    parser.add_argument("--most", type=int, default=10_000, help="looks in one game")
    parser.add_argument("--skip", type=float, default=.1, help="share of the moves that no picture shows")
    parser.add_argument("--trades", action="store_true", help="the players also trade with each other")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    total, refused = Counter(), Counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(follow, range(args.first, args.first + args.games), [args.most] * args.games,
                            [args.skip] * args.games, [args.trades] * args.games):
            print(json.dumps(row), flush=True)
            total.update(row["count"]), refused.update(row["refused"])
    print("all:", dict(total), dict(refused), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
