"""Pinned timing and the single frozen screen. Progress never includes scores."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from action_cards_count import BASE, HARD, OUT, ROOT, hard, save

import numpy as np

from catan.bots import HeuristicBot
from catan.engine import Game, Phase, actions as A
from catan.rl import action_cards, native
from catan.rl.evaluate import wilson
from catan.rl.serving import _pin
from catan.rl.trading import TradeBot, room_moves

BOARDS = range(BASE + 100_000, BASE + 100_600)
TIMING = range(BASE + 2000, BASE + 2020)


def fork(bot: TradeBot) -> TradeBot:
    """Copy the complete seat history. Share read-only networks and the finished opening."""
    planner, search = bot.planner, bot.negotiator
    shared = (bot.weights, planner.weights, planner.main_policy, planner.opener,
              planner.leaves, search.weights, search.replies.values)
    return deepcopy(bot, {id(x): x for x in shared})


def finish(game: Game, bots: list[TradeBot]) -> int | None:
    while not game.is_over:
        moves = room_moves(game)
        game.step(moves[0] if len(moves) == 1 else bots[game.current_player].act(game, moves))
    return game.winner


def rotations(seed: int) -> list[int | None]:
    """Run identical prefixes once. Split the game and all four histories at divergence."""
    game = Game.new(4, seed=seed, player_trades=True)
    bots = [hard(p) for p in range(4)]
    left = set(range(4))
    winners = [None] * 4
    while not game.is_over and left:
        p, moves = game.current_player, room_moves(game)
        if len(moves) == 1:
            game.step(moves[0])
            continue
        if (p in left and game.state.phase == Phase.MAIN and game.state.pending_offer is None
                and (A.KNIGHT in moves or A.MONOPOLY in moves)):
            candidate = fork(bots[p])
            action_cards.enable(candidate)
            choice = candidate.act(game, moves)
            if len(left) == 1:
                bots[p] = candidate
                game.step(choice)
                winners[p] = finish(game, bots)
                left.remove(p)
                break
            usual = bots[p].act(game, moves)
            # A shared Knight move may still lead to a different robber target.
            if choice != usual or choice == A.KNIGHT:
                other = game.clone()
                other.step(choice)
                table = [candidate if q == p else fork(bot) for q, bot in enumerate(bots)]
                winners[p] = finish(other, table)
                left.remove(p)
            game.step(usual)
        else:
            game.step(bots[p].act(game, moves))
    for p in left:
        winners[p] = game.winner
    return winners


def freeze() -> str:
    paths = [Path(__file__), Path(__file__).with_name("action_cards_count.py"), HARD, HARD.with_suffix(".json"),
             native.LIBRARY, *sorted((ROOT / "catan").rglob("*.py")), ROOT / "catan/rl/offer_rank.npz",
             ROOT / "catan/rl/offer_mixed.json"]
    inputs = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths}
    lock = sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    rule = dict(first=BOARDS.start, boards=len(BOARDS), seats=4, threshold=636, lock=lock, inputs=inputs)
    path = OUT / "rule.json"
    if path.exists():
        if json.loads(path.read_text()) != rule:
            raise RuntimeError("Inputs differ from the frozen candidate")
    else:
        save(path, rule)
    return lock


def record(seed: int, lock: str) -> None:
    save(OUT / "match" / f"{seed}.json", dict(seed=seed, lock=lock, winners=rotations(seed)))


def match(lock: str) -> None:
    directory = OUT / "match"
    directory.mkdir(exist_ok=True)
    paths = [directory / f"{seed}.json" for seed in BOARDS]
    missing = [seed for seed, path in zip(BOARDS, paths) if not path.exists()]
    with ProcessPoolExecutor(6) as pool:
        jobs = [pool.submit(record, seed, lock) for seed in missing]
        for i, task in enumerate(as_completed(jobs), len(paths) - len(missing) + 1):
            task.result()
            if i % 25 == 0:
                print(i, "boards saved", flush=True)
    if (OUT / "match.json").exists():
        return
    rows = []
    for seed, path in zip(BOARDS, paths):
        data = json.loads(path.read_text())
        assert data["seed"] == seed and data["lock"] == lock and len(data["winners"]) == 4
        rows.append(sum(p == w for p, w in enumerate(data["winners"])))
    wins, games = sum(rows), len(rows) * 4
    rng = np.random.default_rng(BASE + 300_001)
    draws = rng.choice(rows, size=(10000, len(rows))).sum(1)
    result = dict(lock=lock, wins=wins, games=games, rate=wins / games, passed=wins >= 636,
                  wilson=wilson(wins, games), clustered=np.percentile(draws / games, [2.5, 97.5]).tolist())
    save(OUT / "match.json", result)
    print(result)


def timing(lock: str) -> None:
    """Match v8_play.timing groups, saving calls per game for clustered intervals."""
    _pin()
    folder = OUT / "time"
    folder.mkdir(exist_ok=True)
    candidate = hard(0)
    action_cards.enable(candidate)
    rows = []
    for i, seed in enumerate(TIMING):
        path = folder / f"{seed}.json"
        if not path.exists():
            bots = [HeuristicBot() for _ in range(4)]
            bots[i % 4] = candidate
            calls = dict(trade=[], build=[])
            game = Game.new(4, seed=seed, player_trades=True)
            while not game.is_over:
                moves, p = room_moves(game), game.current_player
                start = perf_counter()
                move = bots[p].act(game, moves)
                elapsed = 1000 * (perf_counter() - start)
                if p == i % 4 and len(moves) > 1:
                    if max(moves) >= A.OFFER:
                        calls["trade"].append(elapsed)
                    if game.state.pending_offer is None:
                        calls["build"].append(elapsed)
                game.step(move)
            save(path, dict(lock=lock, calls=calls))
        row = json.loads(path.read_text())
        assert row["lock"] == lock
        rows.append(row["calls"])
    rng = np.random.default_rng(BASE + 300_002)
    ids = rng.integers(len(rows), size=(4000, len(rows)))
    result = {}
    for key in ("trade", "build"):
        blocks = [np.array(row[key]) for row in rows]
        calls = np.concatenate(blocks)
        draws = [np.percentile(np.concatenate([blocks[j] for j in sample]), 95) for sample in ids]
        result[key] = dict(n=len(calls), p95=float(np.percentile(calls, 95)),
                           interval=np.percentile(draws, [2.5, 97.5]).tolist())
    save(OUT / "time.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("time", "match"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (timing if args.stage == "time" else match)(freeze())
