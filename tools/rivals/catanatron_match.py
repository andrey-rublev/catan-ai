"""One of our AIs against three bots of Catanatron, played in Catanatron's own engine.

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
from dataclasses import replace
from functools import lru_cache
import json
from math import sqrt
import os
from pathlib import Path
import random
import sys
from time import perf_counter

for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), os.environ["CATANATRON"]]

from catanatron.game import Game as Theirs
from catanatron.models.enums import (CITY, DEVELOPMENT_CARDS, RESOURCES, SETTLEMENT, Action, ActionPrompt,
                                     ActionType as T, NodeRef)
from catanatron.models.map import PORT_DIRECTION_TO_NODEREFS
from catanatron.models.player import Color, Player as TheirPlayer
from catanatron.models.tiles import Port
from catanatron.players.minimax import AlphaBetaPlayer
from catanatron.players.value import ValueFunctionPlayer
from catanatron.players.weighted_random import WeightedRandomPlayer

from catan.bots import HeuristicBot
from catan.engine import Board, Game, Phase, State, actions as A
from catan.engine.board import EDGE_VERTICES, GENERIC, HARBOR_EDGES, TILE_XY, VERTEX_XY
from catan.rl.portable import PortableBot
from catan.server.policies import EXPERT

COLORS = (Color.RED, Color.BLUE, Color.ORANGE, Color.WHITE)
CORNER = {NodeRef.NORTH: (0, -2), NodeRef.NORTHEAST: (1, -1), NodeRef.SOUTHEAST: (1, 1), NodeRef.SOUTH: (0, 2),
          NodeRef.SOUTHWEST: (-1, 1), NodeRef.NORTHWEST: (-1, -1)}
# Our card order: knight, road building, year of plenty, monopoly, victory point.
CARDS = ("KNIGHT", "ROAD_BUILDING", "YEAR_OF_PLENTY", "MONOPOLY", "VICTORY_POINT")
MAX_TURNS = 500  # what our networks know; longer games stay at the last turn
CHAMPION = ROOT / "checkpoints" / "v11a-both" / "hard.npz"
BOTS = {"ab2": lambda c: AlphaBetaPlayer(c, 2), "value": ValueFunctionPlayer, "weighted": WeightedRandomPlayer}


def _turned(point: tuple[int, int], k: int) -> tuple[int, int]:
    """One of the 12 symmetries of the hexagon, on our integer lattice."""
    x, y = point
    a, b, c = 3 * x - y, -3 * x - y, 2 * y
    if k >= 6:
        a, b = b, a
    for _ in range(k % 6):
        a, b, c = -c, -a, -b
    return (a - b) // 6, c // 2


class Island:
    """Their coordinates in ours, turned so that the harbours lie where our networks have always seen them."""

    def __init__(self, board):
        tiles, nodes, ports = {}, {}, {}
        for (x, y, z), tile in board.map.tiles.items():
            at = x - y, 3 * z
            for ref, node in tile.nodes.items():
                nodes[node] = at[0] + CORNER[ref][0], at[1] + CORNER[ref][1]
            if isinstance(tile, Port):
                pair = frozenset(tile.nodes[r] for r in PORT_DIRECTION_TO_NODEREFS[tile.direction])
                ports[pair] = GENERIC if tile.resource is None else RESOURCES.index(tile.resource)
        for xyz in board.map.land_tiles:
            tiles[xyz] = xyz[0] - xyz[1], 3 * xyz[2]
        land = {n: p for n, p in nodes.items() if n in board.map.land_nodes}
        ours = {frozenset(EDGE_VERTICES[e]) for e in HARBOR_EDGES}
        for k in range(12):
            self.vertex = {n: VERTEX_XY.index(_turned(p, k)) for n, p in land.items()}
            if {frozenset(self.vertex[n] for n in pair) for pair in ports} == ours:
                break
        else:
            raise ValueError("The harbours fit in no direction")
        self.tile = {xyz: TILE_XY.index(_turned(p, k)) for xyz, p in tiles.items()}
        self.node = {v: n for n, v in self.vertex.items()}
        self.coordinate = {t: xyz for xyz, t in self.tile.items()}
        kinds, numbers, rolls = [-1] * 19, [0] * 19, [[] for _ in range(13)]
        for xyz, tile in board.map.land_tiles.items():
            if tile.resource is not None:
                kinds[self.tile[xyz]], numbers[self.tile[xyz]] = RESOURCES.index(tile.resource), tile.number
        for t, n in enumerate(numbers):
            if n:
                rolls[n].append(t)
        by_edge = {frozenset(self.vertex[n] for n in pair): kind for pair, kind in ports.items()}
        harbors = tuple(by_edge[frozenset(EDGE_VERTICES[e])] for e in HARBOR_EDGES)
        corner = [-1] * 54
        for e, kind in zip(HARBOR_EDGES, harbors):
            for v in EDGE_VERTICES[e]:
                corner[v] = kind
        self.board = Board(tuple(kinds), tuple(numbers), harbors, tuple(corner), tuple(map(tuple, rolls)))
        self.edges = {frozenset(uv): e for e, uv in enumerate(EDGE_VERTICES)}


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
        v = island.vertex[node]
        s.owners[v], s.buildings[v] = seat[color], 2 if kind == CITY else 1
        port = island.board.vertex_harbor[v]
        rates = s.trade_rates[seat[color]]
        if port == GENERIC:
            s.trade_rates[seat[color]] = [min(3, x) for x in rates]
        elif port != -1:
            rates[port] = 2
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
        return act(T.MOVE_ROBBER, (island.coordinate[a], None if b == -1 else theirs.state.colors[b]))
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


@lru_cache(None)
def brain(level: str):
    if level == "medium":
        return HeuristicBot()
    bot = PortableBot(CHAMPION, trades=False)
    if level == "expert":
        planner = bot.planner
        planner.config = planner.joint = replace(planner.config, **EXPERT)
    return bot


class Ours(TheirPlayer):
    def __init__(self, color, level: str):
        super().__init__(color)
        self.bot, self.island, self.board = brain(level), None, None
        self.extra, self.decisions, self.times = Counter(), 0, []

    def decide(self, game: Theirs, playable_actions):
        playable = list(playable_actions)
        if len(playable) == 1:  # includes their random discards
            return playable[0]
        if self.board is not game.state.board.map:
            self.board, self.island = game.state.board.map, Island(game.state.board)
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


def play(seed: int, level: str, bot: str) -> dict:
    """The same board and dice stream for each of our four seats. Their engine shuffles the seats, so ours are fixed here."""
    row = dict(seed=seed, wins=[], points=[], turns=[], extra={}, decisions=0, ours=0., seconds=0.)
    extra, times, start = Counter(), [], perf_counter()
    for seat in range(4):
        ours = BOTS[bot](COLORS[0]) if level == "same" else Ours(COLORS[0], level)
        others = [BOTS[bot](c) for c in COLORS[1:]]
        order = others[:seat] + [ours] + others[seat:]
        sample, random.sample = random.sample, lambda xs, k: list(xs) if xs is order else sample(xs, k)
        try:
            game = Theirs(order, seed=seed)
        finally:
            random.sample = sample
        assert game.state.colors[seat] == ours.color
        random.seed(seed * 4 + seat)
        winner = game.play()
        row["wins"].append(winner == ours.color)
        row["points"].append([game.state.player_state[f"P{i}_ACTUAL_VICTORY_POINTS"] for i in range(4)])
        row["turns"].append(game.state.num_turns)
        if level != "same":
            row["decisions"] += ours.decisions
            extra += ours.extra
            times += ours.times
    times.sort()
    times = times or [0.]
    return row | dict(extra=dict(extra), ours=sum(times), p95=times[int(.95 * len(times))], most=times[-1],
                      seconds=perf_counter() - start)


def wilson(wins: int, games: int) -> list[float]:
    p, z = wins / games, 1.96
    middle, reach = p + z * z / (2 * games), z * sqrt(p * (1 - p) / games + z * z / (4 * games * games))
    return [(middle - reach) / (1 + z * z / games), (middle + reach) / (1 + z * z / games)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bot", choices=BOTS, default="ab2")
    parser.add_argument("--level", choices=("expert", "hard", "medium", "same"), default="expert",
                        help="same: their own bot in our seat, which must win 25%%")
    parser.add_argument("--boards", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2_670_000_000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.level}-vs-{args.bot}.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    seen = {r["seed"] for r in rows}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(play, s, args.level, args.bot) for s in range(args.seed, args.seed + args.boards) if s not in seen]
        for job in as_completed(jobs):
            rows.append(job.result())
            with path.open("a") as file:
                file.write(json.dumps(rows[-1]) + "\n")
            if len(rows) % 10 == 0:
                print(len(rows), sum(sum(r["wins"]) for r in rows), "/", 4 * len(rows), flush=True)
    wins, games = sum(sum(r["wins"]) for r in rows), 4 * len(rows)
    extra = Counter()
    for r in rows:
        extra.update(r["extra"])
    print(json.dumps(dict(level=args.level, bot=args.bot, wins=wins, games=games, rate=wins / games, wilson=wilson(wins, games),
                          seats=[sum(r["wins"][i] for r in rows) for i in range(4)], decisions=sum(r["decisions"] for r in rows),
                          only_theirs=dict(extra), seconds_per_game=sum(r["seconds"] for r in rows) / games), indent=1))


if __name__ == "__main__":
    main()
