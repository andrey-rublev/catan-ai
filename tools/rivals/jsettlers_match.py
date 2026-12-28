"""One of our AIs against three SMART robots of JSettlers, or two against two, played by JSettlers' own server.

JSettlers (github.com/jdmonin/JSettlers2, GPL-3.0) is not part of this repository. RivalServer.java, next to this file, seats our AI
among its robots. At each decision the public position and our own cards are rebuilt in our engine, our AI answers there and the
move goes back. Our legal roads and settlements must equal the server's list, or the game stops with an error.

House rules of that server, the same for every seat: the bank never runs out. Player trades are off unless --trades is given. Then
an offer goes to whoever accepts first. We answer offers of one or two cards of one kind for the same, the only ones our AI knows,
and decline the rest.

    python tools/rivals/jsettlers_match.py --java java --jar jsettlers-2.6.10-full.jar --classes bridge --games 400 --out runs/rivals
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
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
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "rivals")]

from catan.engine import Game, Phase, State, actions as A
from catan.engine.board import GENERIC
from catan.engine.state import Exchange
from catan.rl.trade_search_value import paired
from common import MAX_TURNS, Island, brain, seatings, wilson

CORNERS = ((0, -2), (1, -1), (1, 1), (0, 2), (-1, 1), (-1, -1))  # clockwise from the top, as theirs
# Their resources are clay, ore, sheep, wheat, wood = 1..5; ours are wood, brick, sheep, wheat, ore = 0..4.
OURS = {1: 1, 2: 4, 3: 2, 4: 3, 5: 0, 6: -1}
THEIRS = {v: k for k, v in OURS.items() if v >= 0}
S1A, S1B, S2A, S2B, ROLL, PLAY, ROBBER, FREE1, FREE2, DISCARDS = 5, 6, 10, 11, 15, 20, 33, 40, 41, 50


class Layout(Island):
    """Their hexes laid out from the corners they share."""

    def __init__(self, q):
        hexes = {h: nodes for h, _, _, nodes in q["hexes"]}
        points, nodes = {next(iter(hexes)): (0, 0)}, {}
        while True:
            for h, (x, y) in points.items():
                for n, (dx, dy) in zip(hexes[h], CORNERS):
                    assert nodes.setdefault(n, (x + dx, y + dy)) == (x + dx, y + dy)
            left = [h for h in hexes if h not in points and any(n in nodes for n in hexes[h])]
            if not left:
                break
            i, n = next((i, n) for i, n in enumerate(hexes[left[0]]) if n in nodes)
            points[left[0]] = nodes[n][0] - CORNERS[i][0], nodes[n][1] - CORNERS[i][1]
        assert len(points) == 19 and len(nodes) == 54
        mid = sorted({y for _, y in points.values()})[2]
        middle = sorted(x for x, y in points.values() if y == mid)[2]
        port = dict(q["ports"])
        super().__init__(
            {h: ((points[h][0] - middle, points[h][1] - mid), OURS[kind], number) for h, kind, number, _ in q["hexes"]},
            {n: (x - middle, y - mid) for n, (x, y) in nodes.items()},
            {frozenset(e[1:]): GENERIC if port[e[1]] == 0 else OURS[port[e[1]]] for e in q["edges"] if e[1] in port and e[2] in port})
        self.edge = {e: self.edges[frozenset((self.vertex[a], self.vertex[b]))] for e, a, b in q["edges"]}
        self.road = {i: e for e, i in self.edge.items()}


def position(q, island: Layout, trades: bool = False) -> Game:
    """Seats are counted from the first player, as in our engine. Rivals' cards are placeholders that only their number is read from."""
    seat = lambda pn: (pn - q["first"]) % 4 if pn >= 0 else None
    s = State(island.board, 4, random.Random(0), MAX_TURNS, player_trades=trades)
    me = seat(q["us"])
    s.current_player, s.turn_player = me, seat(q["current"])
    s.bank = [19 - q["held"][THEIRS[r] - 1] for r in range(5)]
    while min(s.bank) < 0:  # more than 19 of a card are out, so count the surplus as the card the bank has most of
        s.bank[s.bank.index(min(s.bank))] += 1
        s.bank[s.bank.index(max(s.bank))] -= 1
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
                island.build(s, i, n, count)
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
    s.bought_this_turn = [*q["fresh"], 0] if q["us"] == q["current"] else [0] * 5  # new point cards matter to nobody
    s.dev_played = q["played"]
    s.dice_roll = 7 if q["rolled"] or state == DISCARDS or s.turn_player != me else 0
    s.offers = tuple(q.get("offers", ()))
    if q.get("dealt"):
        s.last_trade = Exchange(s.turn, me, (me + 1) % 4, s.offers[-1])  # only the turn is read from it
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


def bundle(cards) -> int | None:
    """Our number for these cards, or None if they are not one or two of one kind."""
    kinds = [(OURS[i + 1], n) for i, n in enumerate(cards) if n]
    return kinds[0][0] + 5 * (kinds[0][1] - 1) if len(kinds) == 1 and kinds[0][1] <= 2 else None


def weigh(q, island: Layout, bot, tally: dict) -> str:
    """Take or leave the offers of others: one in a rival's turn, or their answers to our own offer."""
    ours = "counters" in q
    proposals = q["counters"] if ours else [[q["current"], *q["offer"]]]
    best, choice = 0., "decline"
    for pn, give, get in proposals:
        name = "counter" if ours else "asked"
        tally[name] = tally.get(name, 0) + 1
        give, get = bundle(give), bundle(get)
        if give is None or get is None or give % 5 == get % 5:
            tally["unknown"] = tally.get("unknown", 0) + 1
            continue
        game = position(q, island, trades=True)
        s = game.state
        me, seat = s.current_player, (pn - q["first"]) % 4
        (r, n), (t, m) = A.bundle(give), A.bundle(get)
        if s.resources[me][t] < m or 19 - s.bank[r] - s.resources[me][r] < n:
            continue
        # In our own turn a rival's proposal is our offer of the reverse, which that rival has accepted.
        s.pending_offer = A.encode(A.Action(A.ActionType.OFFER, *((get, give) if ours else (give, get))))
        if not ours:
            if bot.act(game, game.legal_actions()) == A.ACCEPT:
                choice = f"accept {pn}"
        elif hasattr(bot, "trader"):
            s.accepted = (seat,)
            c, view = bot.trader.negotiator.policy, s.public_view(me)
            if view.visible_vp[seat] < c.limit:  # as strict as with any other offer that is not ours
                gain, rival = paired(bot.planner, view, c.worlds)[seat]
                score = gain - c.margin - (c.risk + c.danger * max(0, view.visible_vp[seat] - view.my_vp)) * max(0., rival)
                if score > best:
                    best, choice = score, f"accept {pn}"
    if choice != "decline":
        tally["took"] = tally.get("took", 0) + 1
    return choice


def answer(q, island: Layout, bot, trades: bool = False, tally: dict | None = None) -> str:
    tally = {} if tally is None else tally
    if "offer" in q or "counters" in q:
        return weigh(q, island, bot, tally)
    game = position(q, island, trades)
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
    if s.turn <= 12:  # as in our app, offers start after three rounds
        moves = [m for m in moves if m < A.OFFER]
    move = choose(moves)
    kind, a, b = A.decode(move)
    pn = lambda i: -1 if i == -1 else (i + q["first"]) % 4
    if kind == K.BUILD_ROAD:
        return f"road {island.road[a]}"
    if kind == K.BUILD_SETTLEMENT:
        return f"settlement {island.node[a]}"
    if kind == K.BUILD_CITY:
        return f"city {island.node[a]}"
    if kind == K.MOVE_ROBBER:
        return f"robber {island.name[a]} {pn(b)}"
    if kind == K.OFFER:
        q["made"] = move
        tally["offered"] = tally.get("offered", 0) + 1
        (r, n), (t, m) = A.bundle(a), A.bundle(b)
        return f"offer {n} {THEIRS[r]} {m} {THEIRS[t]}"
    if kind == K.TRADE:
        return f"trade {s.trade_rates[s.current_player][a]} {THEIRS[a]} {THEIRS[b]}"
    if kind == K.PLAY_MONOPOLY:
        return f"monopoly {THEIRS[a]}"
    if kind == K.PLAY_YEAR_OF_PLENTY:
        return "plenty " + counts(r for r in (a, b) if r != -1)
    return {K.ROLL: "roll", K.END_TURN: "end", K.BUY_DEV: "buy", K.PLAY_KNIGHT: "knight", K.PLAY_ROAD_BUILDING: "roads"}[kind]


def series(job) -> list[dict]:
    """One server, one game after another."""
    command, games, level, log, trades, count = job
    bots, rows, times, island, setup, moves = {}, [], [], None, 0, 0
    over = None
    turn, offers, tally = None, [], {}
    start = perf_counter()
    with open(log, "w", encoding="utf-8", buffering=1) as noise:
        server = subprocess.Popen([*command, str(games), str(count), *["trades"] * trades], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=noise, text=True,
                                  encoding="utf-8")
        try:
            for line in server.stdout:
                if line.startswith("@ask "):
                    q = json.loads(line[5:])
                    if q["game"] == over:  # one of ours was still thinking about an offer when the other one won
                        server.stdin.write("decline\n")
                        server.stdin.flush()
                        continue
                    if q["us"] not in bots:
                        bots[q["us"]] = brain(level, trades, len(bots))
                    bot = bots[q["us"]]
                    if island is None:
                        island = Layout(q)
                    if q["state"] < ROLL:
                        setup = q["turn"]
                    q["setup_turns"] = setup
                    if q["turn"] != turn:
                        turn, offers = q["turn"], []
                    q["offers"] = offers
                    now = perf_counter()
                    reply = answer(q, island, bot, trades, tally)
                    times.append(perf_counter() - now)
                    moves += 1
                    if "made" in q:
                        offers.append(q["made"])
                    server.stdin.write(reply + "\n")
                    server.stdin.flush()
                    noise.write(f"{q['state']} {reply}\n")
                elif line.startswith("@deal"):
                    tally["deal"] = tally.get("deal", 0) + 1
                elif line.startswith("@over "):
                    r = json.loads(line[6:])
                    times.sort()
                    rows.append(dict(won=r["winner"] in r["us"], finished=r["winner"] >= 0,
                                     seat=(r["us"][0] - r["first"]) % 4 if count == 1 else sorted((i - r["first"]) % 4 for i in r["us"]),
                                     points=r["points"], knights=r["knights"], us=r["us"], turns=r["turns"], decisions=moves, ours=sum(times),
                                     p95=times[int(.95 * len(times))], most=times[-1], seconds=perf_counter() - start, trades=tally))
                    times, island, moves, start = [], None, 0, perf_counter()
                    turn, offers, tally, bots, over = None, [], {}, {}, r["game"]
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--java", default="java")
    parser.add_argument("--jar", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--level", choices=("expert", "hard", "medium"), default="expert")
    parser.add_argument("--trades", action="store_true", help="players may trade with each other")
    parser.add_argument("--ours", type=int, choices=(1, 2), default=1, help="how many of the four seats are ours; two win 50%% if equal")
    parser.add_argument("--games", type=int, default=400)
    parser.add_argument("--batch", type=int, default=5, help="games before a server is replaced")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pair = "2v2-" * (args.ours == 2)
    name = f"{pair}{args.level}-{'trades' if args.trades else 'smart'}"
    path = args.out / f"{pair}{args.level}-vs-smart{'-trades' * args.trades}.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    command = [args.java, "-Djava.awt.headless=true", "-Xmx300m", "-cp", os.pathsep.join(map(str, (args.jar, args.classes))),
               "rivals.RivalServer"]
    left, jobs = args.games - len(rows), []
    while left > 0:
        n = min(args.batch, left)
        jobs.append((command, n, args.level, str(args.out / f"{name}-{len(rows)}-{len(jobs)}.log"), args.trades, args.ours))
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
        tally = {}
        for r in rows:
            for k, n in r.get("trades", {}).items():
                tally[k] = tally.get(k, 0) + n
        print(json.dumps(dict(level=args.level, bot="smart", trades=tally, wins=wins, games=games, rate=wins / games, wilson=wilson(wins, games),
                              failed_servers=failed, unfinished=sum(not r["finished"] for r in rows),
                              seats=[[sum(r["won"] for r in rows if r["seat"] == i), sum(r["seat"] == i for r in rows)]
                                     for i in (range(4) if args.ours == 1 else map(list, seatings(2)))], decisions=sum(r["decisions"] for r in rows),
                              seconds_per_game=sum(r["seconds"] for r in rows) / games), indent=1))


if __name__ == "__main__":
    main()
