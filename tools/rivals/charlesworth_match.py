"""One of our AIs against three copies of Henry Charlesworth's trained network, or two against two, played by its own game code.

The bot (github.com/henrycharlesworth/settlers_of_catan_RL) is not part of this repository; CHARLESWORTH must name its folder. Its
simulator is the referee: at our decisions the public position and our own cards are rebuilt in our engine, our AI answers there and
the move goes back. Our legal building sites must equal the referee's, or the game stops with an error.

House rules of that simulator, the same for every seat: a player with more than 7 cards discards down to 7, a victory-point card only
counts once it is played, one development card a turn, and the number of roads is not limited. Player trades are off, its author's own
setting for playing against it.

    python tools/rivals/charlesworth_match.py --level expert --boards 100 --workers 8 --out runs/charlesworth
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from multiprocessing import get_context
import os
from pathlib import Path
import random
import sys
import tempfile
from time import perf_counter

for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
ROOT = Path(__file__).resolve().parents[2]
# Its game imports a pygame window and its search a wrapper from stable_baselines3. Neither is needed to play.
STUBS = {"ui/__init__.py": "", "ui/display.py": "class Display:\n    pass\n",
         "stable_baselines3/__init__.py": "", "stable_baselines3/common/__init__.py": "",
         "stable_baselines3/common/vec_env/__init__.py": "",
         "stable_baselines3/common/vec_env/base_vec_env.py": '''
from collections import defaultdict
import io
import pickle


def counts(items):
    return defaultdict(int, items)


class Pickler(pickle.Pickler):
    def reducer_override(self, value):  # its games count with "lambda: 0", which cannot be sent to another process
        return (counts, (dict(value),)) if type(value) is defaultdict else NotImplemented


class CloudpickleWrapper:
    def __init__(self, var):
        self.var = var

    def __getstate__(self):
        out = io.BytesIO()
        Pickler(out).dump(self.var)
        return out.getvalue()

    def __setstate__(self, data):
        self.var = pickle.loads(data)
'''}
if "RIVAL_STUBS" not in os.environ:
    os.environ["RIVAL_STUBS"] = tempfile.mkdtemp(prefix="rival-stubs-")
    for _name, _text in STUBS.items():
        _file = Path(os.environ["RIVAL_STUBS"], _name)
        _file.parent.mkdir(parents=True, exist_ok=True)
        _file.write_text(_text)
_PATHS = [os.environ["RIVAL_STUBS"], str(ROOT), str(ROOT / "tools" / "rivals"), os.environ["CHARLESWORTH"]]
sys.path[:0] = _PATHS
os.environ["PYTHONPATH"] = os.pathsep.join(_PATHS)  # for the processes its search starts

import numpy as np
import torch

from catan.engine import Game, Phase, State, actions as A
from catan.engine.board import GENERIC
from common import MAX_TURNS, Island, brain, fit_points, seatings, wilson
from env.wrapper import EnvWrapper
from game.enums import ActionTypes as T, BuildingType, DevelopmentCard as D, Resource
from RL.models import utils as _utils
from RL.models.build_agent_model import build_agent_model

_utils.float = lambda x: float(np.asarray(x).item())  # newer NumPy no longer turns an array of one number into it
WEIGHTS = Path(os.environ["CHARLESWORTH"], "RL", "results", "default_after_update_3825.pt")
OURS = {Resource.Wood: 0, Resource.Brick: 1, Resource.Sheep: 2, Resource.Wheat: 3, Resource.Ore: 4, Resource.Empty: -1}
THEIRS = {v: k for k, v in OURS.items()}
CARDS = (D.Knight, D.RoadBuilding, D.YearOfPlenty, D.Monopoly, D.VictoryPoint)  # in our order
CORNERS = dict(T=(0, -2), TR=(1, -1), BR=(1, 1), B=(0, 2), BL=(-1, 1), TL=(-1, -1))
ROWS = (3, 4, 5, 4, 3)
POINTS = [(2 * i - width + 1, 3 * (row - 2)) for row, width in enumerate(ROWS) for i in range(width)]
MAX_STEPS = 2500  # where its author calls a draw


def layout(board) -> Island:
    nodes = {corner.id: (x + CORNERS[k][0], y + CORNERS[k][1])
             for (x, y), tile in zip(POINTS, board.tiles) for k, corner in tile.corners.items()}
    island = Island({i: (POINTS[i], OURS[tile.resource], tile.value) for i, tile in enumerate(board.tiles)}, nodes,
                    {frozenset(c.id for c in h.corners): GENERIC if h.resource is None else OURS[h.resource] for h in board.harbours})
    island.edge = {e.id: island.edges[frozenset((island.vertex[e.corner_1.id], island.vertex[e.corner_2.id]))] for e in board.edges}
    island.road = {i: e for e, i in island.edge.items()}
    return island


def mover(game):
    """Whose decision it is. With player trades off nobody has an offer to answer."""
    return game.players_to_discard[0] if game.players_need_to_discard else game.players_go


def position(g, me, island: Island) -> Game:
    """Rivals' cards are placeholders that only their number is read from."""
    seat = {p: i for i, p in enumerate(g.player_order)}
    s = State(island.board, 4, random.Random(0), MAX_TURNS)
    s.current_player, s.turn_player = seat[me], seat[g.players_go]
    s.bank = [int(g.resource_bank[THEIRS[r]]) for r in range(5)]
    s.dev_deck = [0] * len(g.development_cards_pile)
    s.robber = island.tile[g.board.robber_tile.id]
    s.longest_road = seat[g.longest_road["player"]] if g.longest_road else None
    s.largest_army = seat[g.largest_army["player"]] if g.largest_army else None
    for corner in g.board.corners:
        if corner.building is not None:
            island.build(s, seat[corner.building.owner], corner.id, 2 if corner.building.type == BuildingType.City else 1)
    for edge in g.board.edges:
        if edge.road is not None:
            s.roads[island.edge[edge.id]] = seat[edge.road]
    for p, i in seat.items():
        player = g.players[p]
        held = sum(player.resources.values())
        shown = player.visible_cards.count(D.VictoryPoint)
        if p == me:
            s.resources[i] = [int(player.resources[THEIRS[r]]) for r in range(5)]
            s.dev_cards[i] = [player.hidden_cards.count(c) for c in CARDS]
            # Our engine would end the game at 10 with cards that still have to be played here.
            s.dev_cards[i][4] = max(0, min(s.dev_cards[i][4] + shown, 9 - (player.victory_points - shown)))
        else:
            s.resources[i] = [held, 0, 0, 0, 0]
            s.dev_cards[i] = [len(player.hidden_cards) + shown, 0, 0, 0, 0]  # ours has no place for shown point cards
        s.knights[i] = player.visible_cards.count(D.Knight)
        s.road_lengths[i] = g.get_longest_path(p) if player.roads else 0
        s.pending_discards[i] = held - 7 if p in g.players_to_discard else 0
    if g.initial_placement_phase:
        placed = g.initial_settlements_placed[me]
        s.setup_index = sum(g.initial_roads_placed.values())
        s.phase = Phase.SETUP_SETTLEMENT if placed == g.initial_roads_placed[me] else Phase.SETUP_ROAD
        if s.phase == Phase.SETUP_ROAD:
            last = g.initial_second_settlement_corners[me] if placed == 2 else next(iter(g.players[me].buildings))
            s.setup_vertex = island.vertex[int(last)]
        return Game(s)
    fit_points(s, seat[me])  # a rival here may hold 10 points without having won
    s.setup_index, s.turn = 8, min(MAX_TURNS - 1, 1 + g.turn)
    s.dev_played = g.played_development_card_this_turn
    s.dice_roll = int(g.die_1 + g.die_2) if g.dice_rolled_this_turn else 0
    if g.players_go == me:
        s.bought_this_turn = [g.development_cards_bought_this_turn.count(c) for c in CARDS]
    if g.players_need_to_discard:
        s.phase = Phase.DISCARD
    elif g.road_building_active[0]:
        s.phase, s.free_roads = Phase.FREE_ROAD, 2 - g.road_building_active[1]
    elif g.can_move_robber:
        s.phase = Phase.ROBBER
    else:
        s.phase = Phase.MAIN if g.dice_rolled_this_turn else Phase.PRE_ROLL
    return Game(s)


def move(kind, **heads) -> list:
    """Their action: one entry per output of their network, of which each kind reads only a few."""
    out = [np.array(0) for _ in range(12)]
    out[0] = np.array(int(kind))
    for name, value in heads.items():
        out[dict(corner=1, edge=2, tile=3, card=4, player=6, first=9, second=10, discard=11)[name]] = np.array(int(value))
    return out


class Ours:
    def __init__(self, level: str, slot: int = 0):
        self.bot, self.island, self.victim, self.times = brain(level, slot=slot), None, None, []

    def act(self, env, me) -> list:
        g = env.game
        if g.just_moved_robber:  # they split the robber from the theft
            player = g.players[me]
            owners = {c.building.owner for c in g.board.robber_tile.corners.values() if c.building is not None} - {me}
            target = self.victim if self.victim in owners else min(owners)
            return move(T.StealResource, player=("next", "next_next", "next_next_next").index(player.player_lookup[target]))
        mine = g.players[me]
        points = mine.hidden_cards.count(D.VictoryPoint)
        playable = (g.players_go == me and not g.initial_placement_phase and not g.players_need_to_discard and not g.can_move_robber
                    and not g.road_building_active[0] and not g.played_development_card_this_turn
                    and points > g.development_cards_bought_this_turn.count(D.VictoryPoint))
        if playable and mine.victory_points + points >= 10:
            return move(T.PlayDevelopmentCard, card=D.VictoryPoint)
        started = perf_counter()
        game = position(g, me, self.island)
        moves = game.legal_actions()
        if not g.development_cards_pile:  # the deck may only hold cards that fit_points() put there
            moves = [m for m in moves if m != A.BUY_DEV]
        self.compare(env, game.state, moves)
        if not moves and game.state.phase == Phase.FREE_ROAD:
            return move(T.PlaceRoad, edge=72)  # their move for "no road fits"
        choice = moves[0] if len(moves) == 1 else self.bot.act(game, moves)
        self.times.append(perf_counter() - started)
        if choice == A.BUY_DEV and not g.development_cards_pile:  # a turn plan does not ask which moves are legal
            choice = A.END_TURN
        if choice == A.END_TURN and playable:  # the turn's card is still free, so make a point count
            return move(T.PlayDevelopmentCard, card=D.VictoryPoint)
        return self.translate(g, choice)

    def compare(self, env, s, moves) -> None:
        theirs = env.get_action_masks()
        if s.phase not in (Phase.MAIN, Phase.SETUP_ROAD, Phase.SETUP_SETTLEMENT, Phase.FREE_ROAD):
            return
        me, island = s.current_player, self.island
        for kind, first, last, places, mask in (
                (T.PlaceRoad, A.ROAD, A.SETTLEMENT, island.edge, theirs[2]),
                (T.PlaceSettlement, A.SETTLEMENT, A.CITY, island.vertex, theirs[1][0]),
                (T.UpgradeToCity, A.CITY, A.DISCARD, island.vertex, theirs[1][1])):
            ours = {m - first for m in moves if first <= m < last}
            allowed = {places[i] for i in np.flatnonzero(mask) if i in places} if theirs[0][kind] else set()
            if ours != allowed and not (kind == T.PlaceRoad and s.roads.count(me) >= 15):
                raise ValueError(f"Different {kind.name}: ours {sorted(ours)}, theirs {sorted(allowed)}")

    def translate(self, g, choice: int) -> list:
        kind, a, b = A.decode(choice)
        K, island = A.ActionType, self.island
        head = lambda r: int(THEIRS[r]) - 1
        if kind == K.MOVE_ROBBER:
            self.victim = g.player_order[b] if b != -1 else None
            return move(T.MoveRobber, tile=island.name[a])
        if kind == K.PLAY_YEAR_OF_PLENTY:
            return move(T.PlayDevelopmentCard, card=D.YearOfPlenty, first=head(a), second=head(a if b == -1 else b))
        return {K.ROLL: lambda: move(T.RollDice), K.END_TURN: lambda: move(T.EndTurn),
                K.BUY_DEV: lambda: move(T.BuyDevelopmentCard),
                K.PLAY_KNIGHT: lambda: move(T.PlayDevelopmentCard, card=D.Knight),
                K.PLAY_ROAD_BUILDING: lambda: move(T.PlayDevelopmentCard, card=D.RoadBuilding),
                K.PLAY_MONOPOLY: lambda: move(T.PlayDevelopmentCard, card=D.Monopoly, first=head(a)),
                K.BUILD_ROAD: lambda: move(T.PlaceRoad, edge=island.road[a]),
                K.BUILD_SETTLEMENT: lambda: move(T.PlaceSettlement, corner=island.node[a]),
                K.BUILD_CITY: lambda: move(T.UpgradeToCity, corner=island.node[a]),
                K.DISCARD: lambda: move(T.DiscardResource, discard=head(a)),
                K.TRADE: lambda: move(T.ExchangeResource, first=head(a), second=head(b))}[kind]()


_STATE: dict = {}


def network():
    if not _STATE:
        torch.set_num_threads(1)
        _STATE["weights"] = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        _STATE["net"] = build_agent_model(device="cpu")
        _STATE["net"].load_state_dict(_STATE["weights"])
        _STATE["net"].eval()
    return _STATE["net"], _STATE["weights"]


def searchers(ids, thinking: float, processes: int):
    """Its stronger player: simulations with the same network, set up as its play.py does."""
    from RL.forward_search_policy.policy import ForwardSearchPolicy
    from RL.forward_search_policy.sample_actions_fn import default_sample_actions
    out = {}
    for p in ids:
        out[p] = ForwardSearchPolicy(network()[1], default_sample_actions, max_init_actions=10, max_depth=15,
                                     max_thinking_time=thinking, gamma=0.999, num_subprocesses=processes,
                                     consider_all_moves_for_opening_placement=True, dont_propose_trades=True, player_id=p)
        out[p].initialise_policy()
    return out


def play(job) -> dict:
    seed, seats, level, bot, thinking, processes = job
    tables = seatings(len(seats))
    net, _ = network()
    started = perf_counter()
    random.seed(seed)
    np.random.seed(seed % 2**32)
    env = EnvWrapper(max_proposed_trades_per_turn=0)
    env.reset()  # the same board and order of players for every seating
    torch.manual_seed(len(tables) * seed + tables.index(seats))
    g = env.game
    side = [g.player_order[i] for i in seats]
    ours = {p: Ours(level, slot) for slot, p in enumerate(side)} if level not in ("same", "search") else {}
    for player in ours.values():
        player.island = layout(g.board)
    thinkers = side * (level == "search") + [p for p in g.player_order if p not in side] * (bot == "search")
    rivals = searchers(thinkers, thinking, processes)
    empty = (torch.zeros(1, net.lstm_size), torch.zeros(1, net.lstm_size))
    alone = torch.ones(1, 1)
    steps, done, simulations = 0, False, []
    try:
        while not done and steps < MAX_STEPS:
            p = mover(g)
            if p in ours:
                action = ours[p].act(env, p)
            else:
                obs = net.obs_to_torch(env._get_obs())
                masks = net.act_masks_to_torch(env.get_action_masks())
                with torch.no_grad():
                    if p in rivals:
                        opening = g.initial_placement_phase and g.initial_settlements_placed[p] == g.initial_roads_placed[p]
                        rivals[p].num_simulations_finished = 0
                        action, _ = rivals[p].act(obs, {q: empty for q in g.player_order}, env.save_state(), masks,
                                                  initial_settlement=opening)
                        simulations.append(int(rivals[p].num_simulations_finished))
                    else:
                        action = net.torch_act_to_np(net.act(obs, empty, alone, masks, deterministic=False)[1])
            _, _, done, _ = env.step(action)
            steps += 1
    finally:
        for r in rivals.values():
            for process in r.processes:
                process.terminate()
    times = sorted(t for player in ours.values() for t in player.times) or [0.]
    tried = [n for n in simulations if n]
    return dict(seed=seed, seat=seats[0] if len(seats) == 1 else list(seats), won=done and env.winner.id in side, finished=done, turns=int(g.turn), steps=steps,
                points=[int(g.players[p].victory_points) for p in g.player_order],
                roads=[len(g.players[p].roads) for p in g.player_order], decisions=len(times), p95=times[int(.95 * len(times))],
                most=times[-1], seconds=perf_counter() - started, simulations=sum(tried) / len(tried) if tried else 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", choices=("expert", "hard", "medium", "same", "search"), default="expert",
                        help="who plays the single seat: ours, or as a check the network itself or its search")
    parser.add_argument("--bot", choices=("network", "search"), default="network")
    parser.add_argument("--thinking", type=float, default=10, help="seconds for each decision of the search")
    parser.add_argument("--processes", type=int, default=1, help="processes of each searching rival")
    parser.add_argument("--ours", type=int, choices=(1, 2), default=1, help="how many of the four seats are ours; two win 50%% if equal")
    parser.add_argument("--boards", type=int, default=100, help="each is played once for every seating of ours")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2_680_000_000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{'2v2-' * (args.ours == 2)}{args.level}-vs-{args.bot}.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    key = lambda seats: seats[0] if args.ours == 1 else list(seats)
    have = [(r["seed"], r["seat"]) for r in rows]
    jobs = [(args.seed + i, seats, args.level, args.bot, args.thinking, args.processes) for i in range(args.boards)
            for seats in seatings(args.ours) if (args.seed + i, key(seats)) not in have]
    # Its search starts processes of its own, which a multiprocessing.Pool would forbid.
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        futures = {pool.submit(play, j): j for j in jobs}
        for future in as_completed(futures):
            if error := future.exception():  # keep the other games
                print("A game stopped:", futures[future][:2], repr(error), flush=True)
                continue
            rows.append(future.result())
            with path.open("a") as file:
                file.write(json.dumps(rows[-1]) + "\n")
            print(len(rows), sum(r["won"] for r in rows), flush=True)
    if not rows:
        return
    wins, games = sum(r["won"] for r in rows), len(rows)
    print(json.dumps(dict(level=args.level, bot=args.bot, wins=wins, games=games, rate=wins / games, wilson=wilson(wins, games),
                          unfinished=sum(not r["finished"] for r in rows),
                          seats=[sum(r["won"] for r in rows if r["seat"] == key(s)) for s in seatings(args.ours)],
                          turns=sum(r["turns"] for r in rows) / games, p95=max(r["p95"] for r in rows), most=max(r["most"] for r in rows),
                          simulations=sum(r["simulations"] for r in rows) / games,
                          seconds_per_game=sum(r["seconds"] for r in rows) / games), indent=1))


if __name__ == "__main__":
    main()
