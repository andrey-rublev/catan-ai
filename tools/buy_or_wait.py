"""Collect paired terminal outcomes without exposing results during collection."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
import os
from pathlib import Path
from random import Random
from time import time
from typing import Callable

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

from catan.engine import Game, Phase, PublicView, actions as A
from catan.rl import native
from catan.rl.encode import encode
from catan.rl.endgame import tactic
from catan.rl.search import determinize
from catan.rl.trading import TradeBot, room_moves
from catan.rl.turn_plans import MAX_ACTIONS, MAX_PLANS, Plan, _reach, play
from tools.next69 import ROOT, building, freeze, hard, save

import numpy as np

BASE = 2_880_000_000_000
OUT = ROOT / "runs/buy_or_wait"
SOURCES = 2000
DEALS = 4


@dataclass(frozen=True)
class Decision:
    view: PublicView
    buy: bool
    plan: Plan


def features(view: PublicView, buy: bool, plan: Plan) -> dict[str, int]:
    p = view.player
    others = [q for q in range(4) if q != p]
    hand = view.resources
    return dict(points=view.my_vp, leader=max(view.visible_vp[q] for q in others),
                knights=view.knights[p], held=view.dev_cards[0],
                rival_knights=max(view.knights[q] for q in others),
                army=int(view.largest_army == p), left=view.deck_size, hand=sum(hand),
                city=max(0, 2 - hand[3]) + max(0, 3 - hand[4]),
                settlement=hand[:4].count(0),
                builds_city=int(any(A.CITY <= m < A.DISCARD for m in plan)),
                builds_settlement=int(any(A.SETTLEMENT <= m < A.CITY for m in plan)),
                buy=int(buy))


def wait_plan(view: PublicView, bot: TradeBot) -> Plan:
    listed = native.turns(view, MAX_PLANS, MAX_ACTIONS)
    if listed is None:
        options = [(line, g) for line, g in _reach(view, MAX_PLANS) if all(map(building, line))]
        plans = [line for line, _ in options]
        leaves = np.stack([encode(g.state.public_view(view.player)).flat() for _, g in options])
    else:
        lines, values = listed
        keep = [i for i, line in enumerate(lines) if all(map(building, line))]
        plans, leaves = [lines[i] for i in keep], values[keep]
    return plans[int(bot.planner.leaves(leaves).argmax())]


def move_for(game: Game, bots: list[TradeBot], moves: list[int], deadline: float) -> int:
    if time() >= deadline:
        raise TimeoutError("Collection budget spent")
    return moves[0] if len(moves) == 1 else bots[game.current_player].act(game, moves)


def eligible(view: PublicView, moves: list[int], suffix: list[int], bot: TradeBot) -> Decision | None:
    buy = suffix[0] == A.BUY_DEV
    if not buy and (suffix[-1] != A.END_TURN or not all(map(building, suffix[:-1]))):
        return None
    if tactic(view, [m for m in moves if m < A.ACTION_SPACE_SIZE]) is not None:
        return None
    plan = wait_plan(view, bot)
    if buy or tuple(suffix[:-1]) == plan:
        return Decision(view, buy, plan)
    return None


def sample(i: int, deadline: float) -> tuple[int, list[Decision]]:
    game = Game.new(4, seed=BASE + i, player_trades=True)
    bots = [hard() for _ in range(4)]
    choices = []
    # Keep the suffix only within this turn. Offers or playing cards after
    # a build rule out a deterministic no-purchase plan for that build.
    actions: list[int] = []
    pending: list[tuple[PublicView, list[int], int]] = []
    while not game.is_over:
        s = game.state
        turn = s.turn
        moves = room_moves(game)
        move = move_for(game, bots, moves, deadline)
        if (s.phase == Phase.MAIN and s.pending_offer is None and A.BUY_DEV in moves
                and (move in (A.BUY_DEV, A.END_TURN) or building(move))):
            pending.append((s.public_view(game.current_player), moves, len(actions)))
        actions.append(move)
        game.step(move)
        if game.is_over or s.turn != turn:
            for view, legal, start in pending:
                decision = eligible(view, legal, actions[start:], bots[view.player])
                if decision is not None:
                    choices.append(decision)
            pending.clear()
            actions.clear()
    return len(choices), Random(BASE + 10_000 + i).sample(choices, min(len(choices), 2))


def branches(view: PublicView, seed: int) -> tuple[Game, Game]:
    world = determinize(view, Random(seed))
    # The search sampler normally suppresses player trades in rollouts.
    s = world.state
    s.player_trades, s.offers, s.last_trade = view.player_trades, view.offers, view.last_trade
    if s.public_view(view.player) != view:
        raise ValueError("Redeal changed the acting seat's observation")
    return world, world.clone()


def step(game: Game, move: int, dice: Random) -> None:
    if move != A.ROLL:
        game.step(move)
        return
    theft = game.state.rng
    game.state.rng = dice
    try:
        game.step(move)
    finally:
        game.state.rng = theft


def finish(game: Game, seed: int, deadline: float, player: Callable = hard) -> int | None:
    bots = [player() for _ in range(4)]
    dice = Random(seed)
    while not game.is_over:
        step(game, move_for(game, bots, room_moves(game), deadline), dice)
    return game.winner


def pair(d: Decision, seed: int, deadline: float) -> tuple[int | None, int | None]:
    buy, wait = branches(d.view, seed)
    buy.step(A.BUY_DEV)
    play(wait, d.plan)
    return finish(buy, seed + 1, deadline), finish(wait, seed + 1, deadline)


def record(i: int, lock: str, deadline: float) -> None:
    count, sampled = sample(i, deadline)
    rows = []
    for k, d in enumerate(sampled):
        first = BASE + 100_000 + 16 * i + 2 * DEALS * k
        wins = [pair(d, first + 2 * j, deadline) for j in range(DEALS)]
        rows.append(dict(turn=d.view.turn, seat=d.view.player, plan=d.plan,
                         x=features(d.view, d.buy, d.plan), first=first, winners=wins))
    save(OUT / "games" / f"{BASE + i}.json",
         dict(seed=BASE + i, eligible=count, decisions=rows, lock=lock))


def main() -> None:
    (OUT / "games").mkdir(parents=True, exist_ok=True)
    clock = OUT / "clock.json"
    if not clock.exists():
        save(clock, dict(start=time()))
    deadline = json.loads(clock.read_bytes())["start"] + 7 * 3600
    script = Path(__file__).resolve()
    lock = freeze(OUT, [script, script.with_name("next69.py")],
                  dict(base=BASE, sources=SOURCES, deals=DEALS))
    manifest = OUT / "complete.json"
    if manifest.exists():
        print(manifest.read_text())
        return

    def missing(i: int) -> bool:
        return not (OUT / "games" / f"{BASE + i}.json").exists()

    todo = [i for i in range(SOURCES) if missing(i)]
    with ProcessPoolExecutor(6) as pool:
        jobs = [pool.submit(record, i, lock, deadline) for i in todo]
        try:
            for n, job in enumerate(as_completed(jobs), 1 + SOURCES - len(todo)):
                try:
                    job.result()
                except TimeoutError:
                    if time() < deadline:
                        raise
                    break
                if n == 1 or n % 20 == 0:
                    print(n, "sources saved", round(time() - deadline + 7 * 3600), "s", flush=True)
        finally:
            for job in jobs:
                job.cancel()
    prefix = next((i for i in range(SOURCES) if missing(i)), SOURCES)
    if prefix < 20:
        raise RuntimeError("Insufficient completed games")
    save(manifest, dict(lock=lock, sources=prefix // 20 * 20, end=time()))


if __name__ == "__main__":
    main()
