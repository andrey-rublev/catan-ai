"""Offline one-decision probes on completed games. Never called by serving."""
import argparse
import json
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path
from random import Random

from catan.bots import HeuristicBot
from catan.engine import Game, Phase, PublicView, actions as A
from .combined_search import SCREEN_SEED
from .loss_replay import GAMES
from .routes import connection
from .train import save_json, worker_pool

PAIRS = 6
FAST = HeuristicBot()


def continuation(game: Game, first: int, seed: int) -> bool:
    """Pair future rolls even when theft shifts the game RNG."""
    sim = game.clone()
    p = sim.current_player
    dice = Random(seed)
    sim.state.rng = Random(f"theft:{seed}")
    action = first
    while True:
        if action == A.ROLL:
            sim.state.rng, dice = dice, sim.state.rng
            sim.step(action)
            sim.state.rng, dice = dice, sim.state.rng
        else:
            sim.step(action)
        if sim.is_over:
            return sim.winner == p
        action = FAST.act(sim, sim.legal_actions())


def probes(game: Game, move: int, counts: Counter) -> dict[str, int]:
    """Compare simple legal alternatives without conditioning on the winner."""
    s, p = game.state, game.current_player
    moves = game.legal_actions()
    choices = {}
    if s.phase == Phase.ROBBER:
        _, tile, victim = A.decode(move)
        counts["placements"] += 1
        counts["steals"] += victim >= 0
        counts["self_blocks"] += any(s.owners[v] == p for v in s.board.tile_vertices[tile])
        # Among safe thefts, separate targeting the strongest victim from
        # maximizing total denied production on the chosen victim's tiles.
        safe = [m for m in moves if A.decode(m).b >= 0 and all(
            s.owners[v] != p for v in s.board.tile_vertices[A.decode(m).a])]
        if safe:
            vp = [s.visible_vp(q) for q in range(4)]
            leaders = max(vp[A.decode(m).b] for m in safe)
            if victim == -1 or vp[victim] < leaders:
                choices["victim"] = FAST.choose(s.public_view(p), [
                    m for m in safe if vp[A.decode(m).b] == leaders])
            same = [m for m in safe if A.decode(m).b == victim]

            def denied(m: int) -> int:
                t = A.decode(m).a
                return (6 - abs(7 - s.board.numbers[t])) * sum(
                    s.buildings[v] for v in s.board.tile_vertices[t])

            if same and max(map(denied, same)) > denied(move):
                choices["tile"] = max(same, key=denied)
    if move == A.ROLL:
        blocked = any(s.owners[v] == p for v in s.board.tile_vertices[s.robber])
        counts["rolls_blocked"] += blocked
        if blocked and A.KNIGHT in moves:
            choices["blocked"] = A.KNIGHT
    if move == A.END_TURN:
        if A.KNIGHT in moves:
            choices["knight"] = A.KNIGHT
        if A.MONOPOLY in moves:
            counts["held_monopoly"] += 1
        if any(A.PLENTY <= m < A.TRADE for m in moves):
            counts["held_plenty"] += 1
    if move == A.KNIGHT:
        counts["knights"] += 1
    if A.MONOPOLY <= move < A.PLENTY or (move == A.END_TURN and A.MONOPOLY in moves):
        outside = [19 - n - h for n, h in zip(s.bank, s.resources[p])]
        if move != A.END_TURN:
            counts["monopolies"] += 1
            counts["monopoly_cards"] += outside[move - A.MONOPOLY]
        if max(outside) >= 3 and (move == A.END_TURN or outside[move - A.MONOPOLY] < max(outside)):
            choices["monopoly"] = A.MONOPOLY + outside.index(max(outside))
    if A.PLENTY <= move < A.TRADE or move >= A.SINGLE_PLENTY:
        counts["plenty"] += 1
    if A.TRADE <= move < A.ROBBER:
        counts["port" if s.trade_rates[p][A.decode(move).a] < 4 else "bank"] += 1
    if s.phase == Phase.MAIN:
        cities = [m for m in moves if A.CITY <= m < A.DISCARD]
        sites = [m for m in moves if A.SETTLEMENT <= m < A.CITY]
        counts["both_builds"] += bool(cities and sites)
        if move in cities:
            counts["cities"] += 1
        if move in sites:
            counts["settlements"] += 1
        if move in sites + [A.END_TURN, A.BUY_DEV] or A.ROAD <= move < A.SETTLEMENT:
            if cities or (sites and move not in sites):
                choices["build"] = FAST.choose(s.public_view(p), cities or sites)
        if move == A.END_TURN or A.PLENTY <= move < A.ROBBER:
            if any(A.PLENTY <= m < A.ROBBER for m in moves):
                other = FAST.choose(s.public_view(p), moves)
                if A.PLENTY <= other < A.TRADE:
                    choices["plenty"] = other
                elif A.TRADE <= other < A.ROBBER:
                    choices["trade"] = other
                elif A.TRADE <= move < A.ROBBER and other == A.END_TURN:
                    choices["trade"] = other
    if s.phase in (Phase.MAIN, Phase.FREE_ROAD) and any(A.ROAD <= m < A.SETTLEMENT for m in moves):
        route, award = connection(s.public_view(p), moves)
        if A.ROAD <= move < A.SETTLEMENT:
            counts["roads"] += 1
            choices["road"] = route
        elif award:
            choices["road"] = route
    return {name: m for name, m in choices.items() if m != move}


def replay(row: dict) -> list[dict]:
    game = Game.new(seed=row["seed"])
    s = game.state
    counts = [Counter() for _ in range(4)]
    tests = [{} for _ in range(4)]
    pending = set()
    idle = set()
    for index, action in enumerate(row["actions"]):
        p = game.current_player
        target = row["seat"] in (None, p)
        holder = s.longest_road
        if s.turn and target:
            for name, other in probes(game, action, counts[p]).items():
                counts[p]["probe_" + name] += 1
                if name in tests[p]:
                    continue
                start = (row["seed"] * 10000 + index) * PAIRS
                seeds = range(start, start + PAIRS)
                delta = sum(int(continuation(game, other, seed)) -
                            int(continuation(game, action, seed)) for seed in seeds)
                tests[p][name] = [s.turn, action, other, delta]
            if action == A.END_TURN:
                counts[p]["turns"] += 1
                counts[p]["blocked_idle"] += p in idle
                counts[p]["unspent_trade"] += p in pending
                idle.discard(p)
                pending.discard(p)
            if A.TRADE <= action < A.ROBBER:
                pending.add(p)
            if action == A.BUY_DEV or A.ROAD <= action < A.DISCARD:
                idle.discard(p)
                pending.discard(p)
        game.step(action)
        if holder != s.longest_road:
            if holder is not None:
                counts[holder]["road_lost"] += 1
            if s.longest_road is not None:
                counts[s.longest_road]["road_taken"] += 1
        if action == A.ROLL and s.board.numbers[s.robber] == s.dice_roll:
            for v in s.board.tile_vertices[s.robber]:
                owner = s.owners[v]
                if owner >= 0:
                    counts[owner]["blocked_cards"] += s.buildings[v]
                    idle.add(owner)
    if not game.is_over or row["winner"] != game.winner:
        raise ValueError("Action trace did not reproduce the recorded result")
    return [dict(seed=row["seed"], seat=p, field="champion" if row["seat"] is None else "heuristic",
                 won=p == game.winner, points=s.victory_points(p), counts=counts[p], tests=tests[p])
            for p in range(4) if row["seat"] in (None, p)]


def summarize(records: list[dict]) -> dict:
    totals = {}
    for field in ("champion", "heuristic"):
        rows = [r for r in records if r["field"] == field]
        outcomes = {}
        deltas = defaultdict(Counter)
        exposures = defaultdict(Counter)
        for won in (False, True):
            group = [r for r in rows if r["won"] == won]
            counts = Counter()
            for row in group:
                counts.update(row["counts"])
                for name, (_, _, _, delta) in row["tests"].items():
                    exposures[name]["wins" if won else "losses"] += 1
                    deltas[name][row["seed"]] += delta
            outcomes["wins" if won else "losses"] = dict(seats=len(group), events=counts)
        for name, by_board in deltas.items():
            # Include zero-probe boards and cluster all four seats on each seed.
            n = len({row["seed"] for row in rows})
            total = sum(by_board.values())
            var = n / (n - 1) * (sum(x * x for x in by_board.values()) - total**2 / n)
            exposures[name].update(delta=total / PAIRS, se=sqrt(max(0., var)) / PAIRS)
        totals[field] = dict(**outcomes, probes=exposures)
    return totals


def tile_review(folder: Path) -> None:
    """Review changes on logged positions only. Future dice are diagnostic."""
    from .endgame import tactic
    from .robber_pressure import redirect

    totals = Counter()
    with (folder / "games.jsonl").open() as log:
        for line in log:
            row = json.loads(line)
            if row["seat"] is not None:
                continue
            game = Game.new(seed=row["seed"])
            state = game.state
            pair = None
            for move in row["actions"]:
                if state.phase == Phase.ROBBER:
                    pair = None
                    totals["placements"] += 1
                    view = state.public_view(game.current_player)
                    moves = game.legal_actions()
                    if tactic(view, moves) is None:
                        other = redirect(view, moves, move, "tile")
                        if other != move:
                            _, old, victim = A.decode(move)
                            new = A.decode(other).a
                            pair = old, new, victim
                            totals["changed"] += 1
                            before, after = (victim_pips(view, t, victim) for t in (old, new))
                            totals["victim_pips_down"] += after < before
                            totals["victim_pips_up"] += after > before
                game.step(move)
                if move == A.ROLL and pair:
                    old, new, victim = pair
                    totals["rolls"] += 1
                    for tile, label in ((old, "original"), (new, "tile")):
                        if state.board.numbers[tile] == state.dice_roll:
                            for v in state.board.tile_vertices[tile]:
                                totals[label] += state.buildings[v]
                                if state.owners[v] == victim:
                                    totals[label + "_victim"] += state.buildings[v]
            if game.winner != row["winner"] or not game.is_over:
                raise ValueError("Unexpected replay result")
    save_json(totals, folder / "tiles.json")


def victim_pips(view: PublicView, tile: int, victim: int) -> int:
    return (6 - abs(7 - view.board.numbers[tile])) * sum(
        view.buildings[v] for v in view.board.tile_vertices[tile] if view.owners[v] == victim)


def analyze(folder: Path, workers: int) -> None:
    rows = [json.loads(line) for line in (folder / "games.jsonl").read_text().splitlines()]
    expected = [(SCREEN_SEED + (i if seat is None else i // 4), seat)
                for i in range(GAMES) for seat in (None, i % 4)]
    if [(r["seed"], r["seat"]) for r in rows] != expected:
        raise ValueError("Expected complete matched logs")
    records = []
    with worker_pool(workers) as pool, (folder / "probes.jsonl").open("x") as log:
        for i, result in enumerate(pool.map(replay, rows, chunksize=4), 1):
            records.extend(result)
            for record in result:
                print(json.dumps(record), file=log)
            if i % 200 == 0:
                print(i, "logs replayed", flush=True)
    summary = dict(seed=SCREEN_SEED, games_per_field=GAMES, pairs=PAIRS, **summarize(records))
    save_json(summary, folder / "summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tiles", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.tiles:
        tile_review(args.output)
    else:
        analyze(args.output, args.workers)
