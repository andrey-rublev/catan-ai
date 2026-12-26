"""One of our AIs against three SMART robots of JSettlers, played by JSettlers' own server.

JSettlers (github.com/jdmonin/JSettlers2, GPL-3.0) is not part of this repository. RivalServer.java, next to this file, seats our AI
among its robots. At each decision the public position and our own cards are rebuilt in our engine, our AI answers there and the
move goes back. Our legal roads and settlements must equal the server's list, or the game stops with an error.

House rules of that server, the same for every seat: the bank never runs out, and player trades are switched off here.

    python tools/rivals/jsettlers_match.py --java java --jar jsettlers-2.6.10-full.jar --classes bridge --games 400 --out runs/rivals
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from math import sqrt
from multiprocessing import get_context
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from catan.bots import HeuristicBot
from catan.engine import Board, Game, Phase, State, actions as A
from catan.engine.board import EDGE_VERTICES, GENERIC, HARBOR_EDGES, TILE_XY, VERTEX_XY
from catan.rl.portable import PortableBot
from catan.server.policies import EXPERT

MAX_TURNS = 500
CHAMPION = ROOT / "checkpoints" / "v11a-both" / "hard.npz"
CORNERS = ((0, -2), (1, -1), (1, 1), (0, 2), (-1, 1), (-1, -1))  # clockwise from the top, as theirs
# Their resources are clay, ore, sheep, wheat, wood = 1..5; ours are wood, brick, sheep, wheat, ore = 0..4.
OURS = {1: 1, 2: 4, 3: 2, 4: 3, 5: 0, 6: -1}
THEIRS = {v: k for k, v in OURS.items() if v >= 0}
S1A, S1B, S2A, S2B, ROLL, PLAY, ROBBER, FREE1, FREE2, DISCARDS = 5, 6, 10, 11, 15, 20, 33, 40, 41, 50


def _turned(point, k):
    """One of the 12 symmetries of the hexagon, on our integer lattice."""
    x, y = point
    a, b, c = 3 * x - y, -3 * x - y, 2 * y
    if k >= 6:
        a, b = b, a
    for _ in range(k % 6):
        a, b, c = -c, -a, -b
    return (a - b) // 6, c // 2


class Island:
    """Their coordinates in ours, laid out from shared corners and turned so that the harbours match."""

    def __init__(self, q):
        hexes = {h: nodes for h, _, _, nodes in q["hexes"]}
        start = next(iter(hexes))
        tiles, nodes = {start: (0, 0)}, {}
        while True:
            for h, (x, y) in tiles.items():
                for n, (dx, dy) in zip(hexes[h], CORNERS):
                    assert nodes.setdefault(n, (x + dx, y + dy)) == (x + dx, y + dy)
            left = [h for h in hexes if h not in tiles and sum(n in nodes for n in hexes[h]) >= 2]
            if not left:
                break
            i, n = next((i, n) for i, n in enumerate(hexes[left[0]]) if n in nodes)
            tiles[left[0]] = nodes[n][0] - CORNERS[i][0], nodes[n][1] - CORNERS[i][1]
        assert len(tiles) == 19 and len(nodes) == 54
        ys = sorted({y for _, y in tiles.values()})
        mid = ys[2]
        middle = sorted(x for x, y in tiles.values() if y == mid)[2]
        tiles = {h: (x - middle, y - mid) for h, (x, y) in tiles.items()}
        nodes = {n: (x - middle, y - mid) for n, (x, y) in nodes.items()}
        port = dict(q["ports"])
        ports = {frozenset(e[1:]): GENERIC if port[e[1]] == 0 else OURS[port[e[1]]]
                 for e in q["edges"] if e[1] in port and e[2] in port}
        assert len(ports) == 9
        ours = {frozenset(EDGE_VERTICES[e]) for e in HARBOR_EDGES}
        for k in range(12):
            self.vertex = {n: VERTEX_XY.index(_turned(p, k)) for n, p in nodes.items()}
            if {frozenset(self.vertex[n] for n in pair) for pair in ports} == ours:
                break
        else:
            raise ValueError("The harbours fit in no direction")
        self.tile = {h: TILE_XY.index(_turned(p, k)) for h, p in tiles.items()}
        edges = {frozenset(uv): e for e, uv in enumerate(EDGE_VERTICES)}
        self.edge = {e: edges[frozenset((self.vertex[a], self.vertex[b]))] for e, a, b in q["edges"]}
        self.node, self.road = ({v: k for k, v in m.items()} for m in (self.vertex, self.edge))
        self.hex = {v: k for k, v in self.tile.items()}
        kinds, numbers, rolls = [-1] * 19, [0] * 19, [[] for _ in range(13)]
        for h, kind, number, _ in q["hexes"]:
            if kind != 6:
                kinds[self.tile[h]], numbers[self.tile[h]] = OURS[kind], number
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


def position(q, island: Island) -> Game:
    """Seats are counted from the first player, as in our engine. Rivals' cards are placeholders that only their number is read from."""
    seat = lambda pn: (pn - q["first"]) % 4 if pn >= 0 else None
    s = State(island.board, 4, random.Random(0), MAX_TURNS)
    me = seat(q["us"])
    s.current_player, s.turn_player = me, seat(q["current"])
    s.bank = [max(0, 19 - q["held"][THEIRS[r] - 1]) for r in range(5)]
    s.dev_deck = [0] * q["deck"]
    s.longest_road, s.largest_army = seat(q["longest"]), seat(q["largest"])
    s.robber = island.tile[q["robber"]]
    for pn, p in enumerate(q["players"]):
        i = seat(pn)
        s.resources[i] = [q["hand"][THEIRS[r] - 1] for r in range(5)] if i == me else [p["cards"], 0, 0, 0, 0]
        s.dev_cards[i] = list(q["dev"]) if i == me else [p["dev"], 0, 0, 0, 0]
        s.knights[i], s.road_lengths[i] = p["knights"], p["length"]
        for kind, count in (("settlements", 1), ("cities", 2)):
            for n in p[kind]:
                v = island.vertex[n]
                s.owners[v], s.buildings[v] = i, count
                port = island.board.vertex_harbor[v]
                if port == GENERIC:
                    s.trade_rates[i] = [min(3, x) for x in s.trade_rates[i]]
                elif port != -1:
                    s.trade_rates[i][port] = 2
        for e in p["roads"]:
            s.roads[island.edge[e]] = i
        s.pending_discards[i] = p["cards"] // 2 if p["discard"] else 0
    state = q["state"]
    if state in (S1A, S1B, S2A, S2B):
        s.setup_index = sum(len(p["roads"]) for p in q["players"])
        s.phase = Phase.SETUP_SETTLEMENT if state in (S1A, S2A) else Phase.SETUP_ROAD
        if s.phase == Phase.SETUP_ROAD:
            s.setup_vertex = island.vertex[q["last"]]
        return Game(s)
    s.setup_index, s.turn = 8, min(MAX_TURNS - 1, max(1, q["turn"] - q["setup_turns"]))
    s.bought_this_turn = list(q["fresh"]) + [0]  # new point cards matter to nobody
    s.dev_played = q["played"]
    s.dice_roll = 7 if q["rolled"] or state == DISCARDS else 0
    if state == ROLL:
        s.phase = Phase.PRE_ROLL
    elif state == PLAY:
        s.phase = Phase.MAIN
    elif state == ROBBER:
        s.phase = Phase.ROBBER
    elif state in (FREE1, FREE2):
        s.phase, s.free_roads = Phase.FREE_ROAD, 2 if state == FREE1 else 1
    elif state == DISCARDS:
        s.phase = Phase.DISCARD
    else:
        raise ValueError(f"Unknown state {state}")
    return Game(s)


def counts(cards) -> str:
    out = [0] * 5
    for r in cards:
        out[THEIRS[r] - 1] += 1
    return " ".join(map(str, out))


def answer(q, island: Island, bot) -> str:
    game = position(q, island)
    s, K = game.state, A.ActionType
    choose = lambda moves: moves[0] if len(moves) == 1 else bot.act(game, moves)
    if s.phase == Phase.DISCARD:
        cards, me = [], s.current_player
        while s.phase == Phase.DISCARD and s.current_player == me:
            move = choose(game.legal_actions())
            cards.append(A.decode(move).a)
            game.step(move)
        return "discard " + counts(cards)
    moves = game.legal_actions()
    if not moves and s.phase == Phase.FREE_ROAD:
        return "norail"
    if s.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD, Phase.FREE_ROAD, Phase.MAIN):  # compare what may be built
        hand = s.resources[s.current_player]
        for first, last, theirs, ready in ((A.ROAD, A.SETTLEMENT, {island.edge[e] for e in q["road_sites"]}, hand[0] and hand[1]),
                                           (A.SETTLEMENT, A.CITY, {island.vertex[n] for n in q["sites"]}, all(hand[:4]))):
            ours = {m - first for m in moves if first <= m < last}
            if (ours or (s.phase == Phase.MAIN and ready)) and ours != theirs:
                if s.phase == Phase.SETUP_ROAD and ours <= theirs:
                    continue  # their list still holds roads at the first settlement
                pieces = q["players"][q["us"]]
                full = len(pieces["roads"]) == 15 if first == A.ROAD else len(pieces["settlements"]) == 5
                if ours or not full:
                    raise ValueError(f"Different sites in state {q['state']}: ours {sorted(ours)}, theirs {sorted(theirs)}")
    kind, a, b = A.decode(choose(moves))
    pn = lambda i: -1 if i == -1 else (i + q["first"]) % 4
    if kind == K.BUILD_ROAD:
        return f"road {island.road[a]}"
    if kind == K.BUILD_SETTLEMENT:
        return f"settlement {island.node[a]}"
    if kind == K.BUILD_CITY:
        return f"city {island.node[a]}"
    if kind == K.MOVE_ROBBER:
        return f"robber {island.hex[a]} {pn(b)}"
    if kind == K.TRADE:
        return f"trade {s.trade_rates[s.current_player][a]} {THEIRS[a]} {THEIRS[b]}"
    if kind == K.PLAY_MONOPOLY:
        return f"monopoly {THEIRS[a]}"
    if kind == K.PLAY_YEAR_OF_PLENTY:
        return "plenty " + counts(r for r in (a, b) if r != -1)
    return {K.ROLL: "roll", K.END_TURN: "end", K.BUY_DEV: "buy", K.PLAY_KNIGHT: "knight", K.PLAY_ROAD_BUILDING: "roads"}[kind]


def brain(level: str):
    if level == "medium":
        return HeuristicBot()
    bot = PortableBot(CHAMPION, trades=False)
    if level == "expert":
        planner = bot.planner
        planner.config = planner.joint = replace(planner.config, **EXPERT)
    return bot


def series(job) -> list[dict]:
    """One server, one game after another."""
    command, games, level, log = job
    bot, rows, times, island, setup, moves = brain(level), [], [], None, 0, 0
    start = perf_counter()
    with open(log, "w", encoding="utf-8", buffering=1) as noise:
        server = subprocess.Popen([*command, str(games)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=noise, text=True,
                                  encoding="utf-8")
        try:
            for line in server.stdout:
                if line.startswith("@ask "):
                    q = json.loads(line[5:])
                    if island is None:
                        island = Island(q)
                    if q["state"] < ROLL:
                        setup = q["turn"]
                    q["setup_turns"] = setup
                    now = perf_counter()
                    reply = answer(q, island, bot)
                    times.append(perf_counter() - now)
                    moves += 1
                    server.stdin.write(reply + "\n")
                    server.stdin.flush()
                    noise.write(f"{q['state']} {reply}\n")
                elif line.startswith("@over "):
                    r = json.loads(line[6:])
                    times.sort()
                    rows.append(dict(won=r["winner"] == r["us"], finished=r["winner"] >= 0, seat=(r["us"] - r["first"]) % 4,
                                     points=r["points"], knights=r["knights"], us=r["us"], turns=r["turns"], decisions=moves, ours=sum(times),
                                     p95=times[int(.95 * len(times))], most=times[-1], seconds=perf_counter() - start))
                    times, island, moves, start = [], None, 0, perf_counter()
                elif line.startswith("@fail"):
                    raise RuntimeError(line.strip())
                else:
                    noise.write(line)
                if len(rows) == games:
                    break
        finally:
            server.kill()
    if len(rows) < games:
        raise RuntimeError(f"Ended after {len(rows)} of {games} games, see {log}")
    return rows


def wilson(wins: int, games: int) -> list[float]:
    p, z = wins / games, 1.96
    middle, reach = p + z * z / (2 * games), z * sqrt(p * (1 - p) / games + z * z / (4 * games * games))
    return [(middle - reach) / (1 + z * z / games), (middle + reach) / (1 + z * z / games)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--java", default="java")
    parser.add_argument("--jar", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--level", choices=("expert", "hard", "medium"), default="expert")
    parser.add_argument("--games", type=int, default=400)
    parser.add_argument("--batch", type=int, default=5, help="games before a server is replaced")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.level}-vs-smart.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    command = [args.java, "-Djava.awt.headless=true", "-Xmx300m", "-cp", os.pathsep.join(map(str, (args.jar, args.classes))),
               "rivals.RivalServer"]
    left, jobs = args.games - len(rows), []
    while left > 0:
        n = min(args.batch, left)
        jobs.append((command, n, args.level, str(args.out / f"{args.level}-smart-{len(rows)}-{len(jobs)}.log")))
        left -= n
    failed = 0
    with get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool, ThreadPoolExecutor(args.workers) as threads:
        for job in [threads.submit(pool.apply, series, (j,)) for j in jobs]:
            try:
                new = job.result()
            except Exception as error:
                failed += 1
                print("A server stopped:", error, flush=True)
                continue
            rows += new
            with path.open("a") as file:
                file.writelines(json.dumps(r) + "\n" for r in new)
            print(len(rows), sum(r["won"] for r in rows), flush=True)
    wins, games = sum(r["won"] for r in rows), len(rows)
    if games:
        print(json.dumps(dict(level=args.level, bot="smart", wins=wins, games=games, rate=wins / games, wilson=wilson(wins, games),
                              failed_servers=failed, unfinished=sum(not r["finished"] for r in rows),
                              seats=[[sum(r["won"] for r in rows if r["seat"] == i), sum(r["seat"] == i for r in rows)]
                                     for i in range(4)], decisions=sum(r["decisions"] for r in rows),
                              seconds_per_game=sum(r["seconds"] for r in rows) / games), indent=1))


if __name__ == "__main__":
    main()
