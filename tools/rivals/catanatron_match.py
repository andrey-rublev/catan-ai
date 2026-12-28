"""One of our AIs against three bots of Catanatron, or two against two, played in Catanatron's own engine.

Catanatron (github.com/bcollazo/catanatron, GPL-3.0) is not part of this repository. Unpack it elsewhere and name its folder in
CATANATRON. At each decision its public position, and the acting seat's own cards, are rebuilt in our engine. Our AI answers there
and the move is translated back. Every one of our legal moves must be legal there too, or the game stops with an error.

House rules of that engine, the same for every seat: cards lost to a 7 are drawn at random instead of chosen, nobody trades with
other players, and numbers lie in the official spiral. Its search bots copy the real game, so they see hidden cards. Ours does not.

    $env:CATANATRON = "...\\catanatron-<commit>\\catanatron"
    python tools/rivals/catanatron_match.py --bot ab2 --level expert --boards 100 --workers 8 --out runs/rivals
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter

for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "rivals"), os.environ["CATANATRON"]]

from catanatron.game import Game as Theirs
from catanatron.models.enums import (CITY, DEVELOPMENT_CARDS, RESOURCES, SETTLEMENT, Action, ActionPrompt,
                                     ActionType as T, NodeRef)
from catanatron.models.map import PORT_DIRECTION_TO_NODEREFS
from catanatron.models.player import Color, Player as TheirPlayer
from catanatron.models.tiles import Port
from catanatron.players.minimax import AlphaBetaPlayer
from catanatron.players.value import ValueFunctionPlayer
from catanatron.players.weighted_random import WeightedRandomPlayer

from catan.engine import Game, Phase, State, actions as A
from catan.engine.board import EDGE_VERTICES, GENERIC
from common import MAX_TURNS, Island, brain, seatings, wilson

COLORS = (Color.RED, Color.BLUE, Color.ORANGE, Color.WHITE)
CORNER = {NodeRef.NORTH: (0, -2), NodeRef.NORTHEAST: (1, -1), NodeRef.SOUTHEAST: (1, 1), NodeRef.SOUTH: (0, 2),
          NodeRef.SOUTHWEST: (-1, 1), NodeRef.NORTHWEST: (-1, -1)}
# Our card order: knight, road building, year of plenty, monopoly, victory point.
CARDS = ("KNIGHT", "ROAD_BUILDING", "YEAR_OF_PLENTY", "MONOPOLY", "VICTORY_POINT")
BOTS = {"ab2": lambda c: AlphaBetaPlayer(c, 2), "value": ValueFunctionPlayer, "weighted": WeightedRandomPlayer}


def layout(board) -> Island:
    tiles, nodes, ports = {}, {}, {}
    for (x, y, z), tile in board.map.tiles.items():
        for ref, node in tile.nodes.items():
            nodes[node] = x - y + CORNER[ref][0], 3 * z + CORNER[ref][1]
        if isinstance(tile, Port):
            pair = frozenset(tile.nodes[r] for r in PORT_DIRECTION_TO_NODEREFS[tile.direction])
            ports[pair] = GENERIC if tile.resource is None else RESOURCES.index(tile.resource)
    for (x, y, z), tile in board.map.land_tiles.items():
        kind = -1 if tile.resource is None else RESOURCES.index(tile.resource)
        tiles[x, y, z] = (x - y, 3 * z), kind, tile.number
    return Island(tiles, {n: p for n, p in nodes.items() if n in board.map.land_nodes}, ports)


def position(theirs: Theirs, island: Island) -> Game:
    """Their state as ours. The caller must show our AI nothing but the acting seat's public view."""
    t = theirs.state
    n = len(t.colors)
    s = State(island.board, n, random.Random(0), MAX_TURNS)
    seat = t.color_to_index
    own = lambda i, key: t.player_state[f"P{i}_{key}"]
    s.current_player, s.turn_player = t.current_player_index, t.current_turn_index
    s.bank = list(t.resource_freqdeck)
    s.resources = [[own(i, f"{r}_IN_HAND") for r in RESOURCES] for i in range(n)]
    s.dev_cards = [[own(i, f"{c}_IN_HAND") for c in CARDS] for i in range(n)]
    s.dev_deck = [CARDS.index(c) for c in t.development_listdeck]
    s.knights = [own(i, "PLAYED_KNIGHT") for i in range(n)]
    s.road_lengths = [own(i, "LONGEST_ROAD_LENGTH") for i in range(n)]
    s.longest_road = next((i for i in range(n) if own(i, "HAS_ROAD")), None)
    s.largest_army = next((i for i in range(n) if own(i, "HAS_ARMY")), None)
    s.robber = island.tile[t.board.robber_coordinate]
    for node, (color, kind) in t.board.buildings.items():
        island.build(s, seat[color], node, 2 if kind == CITY else 1)
    for edge, color in t.board.roads.items():
        s.roads[island.edges[frozenset(island.vertex[x] for x in edge)]] = seat[color]

    # What happened since this turn began.
    dice, bought = 0, [0] * 5
    for record in reversed(t.action_records):
        kind = record.action.action_type
        if kind == T.END_TURN:
            break
        if kind == T.ROLL:
            dice = sum(record.result)
        elif kind == T.BUY_DEVELOPMENT_CARD:
            bought[CARDS.index(record.result)] += 1
    s.dice_roll, s.bought_this_turn = dice, bought
    s.dev_played = own(s.turn_player, "HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN")
    if t.is_initial_build_phase:
        s.setup_index = len(t.board.roads) // 2  # they store both directions of each road
        s.turn = 0
        if t.current_prompt == ActionPrompt.BUILD_INITIAL_ROAD:
            s.phase = Phase.SETUP_ROAD
            s.setup_vertex = island.vertex[t.buildings_by_color[t.current_color()][SETTLEMENT][-1]]
        else:
            s.phase = Phase.SETUP_SETTLEMENT
        return Game(s)
    s.setup_index = 2 * n
    s.turn = min(MAX_TURNS - 1, 1 + sum(r.action.action_type == T.END_TURN for r in t.action_records))
    if t.current_prompt == ActionPrompt.MOVE_ROBBER:
        s.phase = Phase.ROBBER
    elif t.is_road_building:
        s.phase, s.free_roads = Phase.FREE_ROAD, t.free_roads_available
    else:
        assert t.current_prompt == ActionPrompt.PLAY_TURN, t.current_prompt
        s.phase = Phase.MAIN if own(s.turn_player, "HAS_ROLLED") else Phase.PRE_ROLL
    return Game(s)


def translate(move: int, game: Game, theirs: Theirs, island: Island) -> Action:
    kind, a, b = A.decode(move)
    s, color, K = game.state, theirs.state.current_color(), A.ActionType
    act = lambda name, value=None: Action(color, name, value)
    if kind == K.BUILD_ROAD:
        nodes = tuple(sorted(island.node[v] for v in EDGE_VERTICES[a]))
        return act(T.BUILD_ROAD, nodes)
    if kind in (K.BUILD_SETTLEMENT, K.BUILD_CITY):
        return act(T.BUILD_SETTLEMENT if kind == K.BUILD_SETTLEMENT else T.BUILD_CITY, island.node[a])
    if kind == K.MOVE_ROBBER:
        return act(T.MOVE_ROBBER, (island.name[a], None if b == -1 else theirs.state.colors[b]))
    if kind == K.TRADE:
        rate = s.trade_rates[s.current_player][a]
        return act(T.MARITIME_TRADE, (*[RESOURCES[a]] * rate, *[None] * (4 - rate), RESOURCES[b]))
    if kind == K.PLAY_YEAR_OF_PLENTY:
        return act(T.PLAY_YEAR_OF_PLENTY, tuple(RESOURCES[r] for r in (a, b) if r != -1))
    if kind == K.PLAY_MONOPOLY:
        return act(T.PLAY_MONOPOLY, RESOURCES[a])
    return act({K.ROLL: T.ROLL, K.END_TURN: T.END_TURN, K.BUY_DEV: T.BUY_DEVELOPMENT_CARD, K.PLAY_KNIGHT: T.PLAY_KNIGHT_CARD,
                K.PLAY_ROAD_BUILDING: T.PLAY_ROAD_BUILDING}[kind])


def _plain(action: Action):
    """Their moves without the order of an edge's ends or of two chosen cards."""
    value = action.value
    if action.action_type in (T.BUILD_ROAD, T.PLAY_YEAR_OF_PLENTY):
        value = tuple(sorted(value))
    return action.action_type, value


class Ours(TheirPlayer):
    def __init__(self, color, level: str, slot: int = 0):
        super().__init__(color)
        self.bot, self.island, self.board = brain(level, slot=slot), None, None
        self.extra, self.decisions, self.times = Counter(), 0, []

    def decide(self, game: Theirs, playable_actions):
        playable = list(playable_actions)
        if len(playable) == 1:  # includes their random discards
            return playable[0]
        if self.board is not game.state.board.map:
            self.board, self.island = game.state.board.map, layout(game.state.board)
        ours = position(game, self.island)
        moves = ours.legal_actions()
        theirs = {_plain(a): a for a in playable}
        named = {m: _plain(translate(m, ours, game, self.island)) for m in moves}
        self.decisions += 1
        for kind, _ in set(theirs) - set(named.values()):
            self.extra[kind.name] += 1
        wrong = [x for x in named.values() if x not in theirs]
        if wrong:
            raise ValueError(f"Not legal there: {wrong[:4]}, prompt {game.state.current_prompt}, theirs {list(theirs)[:8]}")
        start = perf_counter()
        move = moves[0] if len(moves) == 1 else self.bot.act(ours, moves)
        self.times.append(perf_counter() - start)
        return theirs[named[move]]


def play(seed: int, level: str, bot: str, count: int = 1) -> dict:
    """The same board and dice stream for every seating of ours. Their engine shuffles the seats, so ours are fixed here."""
    row = dict(seed=seed, wins=[], points=[], turns=[], extra={}, decisions=0, ours=0., seconds=0.)
    extra, times, start = Counter(), [], perf_counter()
    tables = seatings(count)
    for number, seats in enumerate(tables):
        order = [BOTS[bot](c) if level == "same" or i not in seats else Ours(c, level, seats.index(i)) for i, c in enumerate(COLORS)]
        sample, random.sample = random.sample, lambda xs, k: list(xs) if xs is order else sample(xs, k)
        try:
            game = Theirs(order, seed=seed)
        finally:
            random.sample = sample
        assert game.state.colors == COLORS
        random.seed(seed * len(tables) + number)
        winner = game.play()
        row["wins"].append(winner in [COLORS[i] for i in seats])
        row["points"].append([game.state.player_state[f"P{i}_ACTUAL_VICTORY_POINTS"] for i in range(4)])
        row["turns"].append(game.state.num_turns)
        for ours in (p for p in order if isinstance(p, Ours)):
            row["decisions"] += ours.decisions
            extra += ours.extra
            times += ours.times
    times.sort()
    times = times or [0.]
    return row | dict(extra=dict(extra), ours=sum(times), p95=times[int(.95 * len(times))], most=times[-1],
                      seconds=perf_counter() - start)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bot", choices=BOTS, default="ab2")
    parser.add_argument("--level", choices=("expert", "hard", "medium", "same"), default="expert",
                        help="same: their own bot in our seat, which must win 25%%")
    parser.add_argument("--ours", type=int, choices=(1, 2), default=1, help="how many of the four seats are ours; two win 50%% if equal")
    parser.add_argument("--boards", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2_670_000_000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{'2v2-' * (args.ours == 2)}{args.level}-vs-{args.bot}.jsonl"
    tables = len(seatings(args.ours))
    rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    seen = {r["seed"] for r in rows}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(play, s, args.level, args.bot, args.ours) for s in range(args.seed, args.seed + args.boards) if s not in seen]
        for job in as_completed(jobs):
            rows.append(job.result())
            with path.open("a") as file:
                file.write(json.dumps(rows[-1]) + "\n")
            if len(rows) % 10 == 0:
                print(len(rows), sum(sum(r["wins"]) for r in rows), "/", tables * len(rows), flush=True)
    wins, games = sum(sum(r["wins"]) for r in rows), tables * len(rows)
    extra = Counter()
    for r in rows:
        extra.update(r["extra"])
    print(json.dumps(dict(level=args.level, bot=args.bot, wins=wins, games=games, rate=wins / games, wilson=wilson(wins, games),
                          seats=[sum(r["wins"][i] for r in rows) for i in range(tables)], decisions=sum(r["decisions"] for r in rows),
                          only_theirs=dict(extra), seconds_per_game=sum(r["seconds"] for r in rows) / games), indent=1))


if __name__ == "__main__":
    main()
