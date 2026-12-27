"""Compiled rollouts for the whole-turn search. Optional: without the library, the Python code makes the same decisions.

    .venv\\Scripts\\python.exe -m catan.rl.native     # compile catan/rl/native_rollout.c with Visual Studio's C compiler

The library lands next to its source and is not in git. It records the hash of the source it was built from, and a library
built from another version is ignored. ``TIDEHOLD_NATIVE=0`` turns it off.
"""
from array import array
from collections.abc import Sequence
import ctypes
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np

from catan.bots import HeuristicBot
from catan.bots.heuristic import HeuristicWeights
from catan.engine import Board, Game, PublicView
from catan.engine.board import EDGE_VERTICES, TILE_VERTICES, VERTEX_EDGES, VERTEX_NEIGHBORS, VERTEX_TILES
from catan.engine.state import State
from .encode import INPUT_SIZE, _terrain

SOURCE = Path(__file__).with_name("native_rollout.c")
LIBRARY = SOURCE.with_suffix(".dll")
MOST_ARMS = 64
MOST_MOVES = 4  # in a listed plan
_FIRST_STREAM = Random(0).getstate()[1]  # what turn_plans._reach deals from
Arm = tuple[Sequence[int], bool]  # moves, and whether to pass the turn after them


def _digest() -> str:
    return sha256(SOURCE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


def _open(path: Path) -> ctypes.CDLL | None:
    if os.environ.get("TIDEHOLD_NATIVE") == "0" or not path.exists():
        return None
    try:
        lib = ctypes.CDLL(str(path))
    except OSError:
        return None
    lib.source.restype = ctypes.c_char_p
    # The packaged app has no source file to compare with.
    if SOURCE.exists() and lib.source().decode() != _digest():
        return None
    flat = [x for table, width in ((TILE_VERTICES, 6), (VERTEX_TILES, 3), (VERTEX_EDGES, 3), (VERTEX_NEIGHBORS, 3),
                                   (EDGE_VERTICES, 2)) for row in table for x in (*row, *[-1] * (width - len(row)))]
    w = HeuristicWeights()
    weights = (*w.resource_value, w.diversity, w.scarcity, w.generic_port, w.specific_port, w.road_discount, w.leader,
               w.steal, w.monopoly_minimum)
    # Python 3.12 made sum() of floats compensated, which can decide between two nearly equal sites.
    lib.setup((ctypes.c_int8 * len(flat))(*flat), (ctypes.c_double * len(weights))(*weights),
              int(sys.version_info >= (3, 12)))
    i, at = ctypes.c_int, ctypes.c_void_p
    lib.rollouts.argtypes = [at, i, i, at, at, at, at, at, i, at, at, ctypes.c_char_p, i, i, i, at, i, at, at, at]
    lib.dealt_rollouts.argtypes = [at, i, i, at, at, i, at, at, i, at, at, ctypes.c_char_p, i, i, i, at, at, at]
    lib.scripted_rollouts.argtypes = [at, i, i, at, at, i, at, at, i, i, i, at, at]
    lib.traded_rollouts.argtypes = [at, i, i, at, at, i, at, at, i, i, i, at, i, at, at, at, ctypes.c_char_p, at, at]
    lib.reach.argtypes = [at, i, i, at, at, at, at, i, i, i, at, at, at]
    lib.net_values.argtypes = [at, i, i, i, i, at, i, at, at]
    lib.net_values.restype = None
    return lib


_LIB = None if __name__ == "__main__" else _open(LIBRARY)  # A loaded library cannot be replaced.
_WEIGHTS = HeuristicWeights()


def ready(bot) -> bool:
    """Whether ``bot`` (a SearchBot) finishes its rollouts with the policy that is compiled."""
    return (_LIB is not None and not bot.rollout_steps and type(bot.fast) is HeuristicBot
            and bot.fast.weights == _WEIGHTS)


@lru_cache(maxsize=16)
def _island(board: Board) -> tuple[array, np.ndarray]:
    tiles, vertices = _terrain(board)
    return array("b", (*board.resources, *board.numbers, *board.vertex_harbor)), np.concatenate((tiles, vertices), None)


def _pack(s: State | PublicView, hands: Sequence[Sequence[int]], cards: Sequence[Sequence[int]], deck: Sequence[int],
          deck_size: int) -> array:
    """The fields of ``Packed`` in native_rollout.c, in order."""
    flag = lambda seat: -1 if seat is None else seat
    out = array("b", s.owners)
    for part in (s.buildings, s.roads, *hands, s.bank, *s.trade_rates, *cards, s.bought_this_turn, s.knights,
                 s.road_lengths, s.pending_discards, deck, [0] * (25 - len(deck)),
                 (deck_size, s.robber, s.phase, s.current_player, s.turn_player, s.dice_roll, s.dev_played,
                  s.free_roads, flag(s.largest_army), flag(s.longest_road), flag(s.winner), s.setup_index)):
        out.extend(part)
    return out


def _pack_state(s: State) -> array:
    return _pack(s, s.resources, s.dev_cards, s.dev_deck, len(s.dev_deck))


def _pack_view(view: PublicView) -> array:
    """What one seat knows, with empty hands for the others."""
    others = lambda own: [own if seat == view.player else (0,) * 5 for seat in range(4)]
    return _pack(view, others(view.resources), others(view.dev_cards), (), view.deck_size)


def _stream(state: tuple) -> array:
    return array("I", state[1])


def _at(values: array) -> int:
    return values.buffer_info()[0]


class _Arms:
    """Arms in the library's layout, with room for the answers of ``worlds`` worlds."""

    def __init__(self, arms: Sequence[Arm], worlds: int = 1, seats: int = 1):
        if len(arms) > MOST_ARMS:
            raise ValueError(f"At most {MOST_ARMS} arms")
        self.count = len(arms)
        self.moves, self.starts = array("h"), array("i", [0])
        for line, _ in arms:
            self.moves.extend(line)
            self.starts.append(len(self.moves))
        self.closes = bytes(close for _, close in arms)
        self.same, self.winners = (array("i", bytes(4 * worlds * self.count)) for _ in range(2))
        self.features = np.empty((worlds * self.count * seats, INPUT_SIZE), np.float32)

    def lines(self) -> tuple[int, int, int, bytes]:
        return self.count, _at(self.moves), _at(self.starts), self.closes

    def answers(self) -> tuple[int, int, int]:
        return _at(self.same), _at(self.winners), self.features.ctypes.data


def _dealt_early(view: PublicView) -> bool:
    """Hands before the first roll follow from the settlements. Only determinize() knows how."""
    return view.turn == 0 or (view.turn == 1 and not view.dice_roll and not view.dev_played)


def _counts(view: PublicView) -> array:
    return array("b", (*view.resource_counts, *view.dev_counts, *view.visible_vp))


def rollouts(world: Game, arms: Sequence[Arm], steals: tuple, dice: tuple | list[int], p: int, end: int, *,
             seats: Sequence[int] = (), merge: bool = False) -> tuple[list[int], list[int], np.ndarray]:
    """Finish every arm of one world after setup, as ``SearchBot._advance`` would. ``world`` is not changed.

    ``steals`` and ``dice`` are ``Random.getstate()`` values that every arm starts from. A list for ``dice`` holds one
    index into the engine's 36 ordered rolls for every turn up to ``end`` instead. Returns, per arm, the arm it repeats
    (itself unless ``merge`` found an earlier equal turn) and its winner: -1 for none, -2 for a game still open. Then, for
    every open arm that repeats nothing, one row of features per seat in ``seats`` (default ``p``).
    """
    s = world.state
    seats = array("i", seats or (p,))
    island, land = _island(s.board)
    packed, steal_state = _pack_state(s), _stream(steals)
    scripted = isinstance(dice, list)
    if scripted:
        _check_script(s, dice, p, end)
    source = array("b", dice) if scripted else _stream(dice)
    x = _Arms(arms, seats=len(seats))
    rows = _LIB.rollouts(_at(packed), s.turn, s.max_turns, _at(island), land.ctypes.data, _at(steal_state),
                         None if scripted else _at(source), _at(source) if scripted else None, *x.lines(), p, end,
                         len(seats), _at(seats), merge, *x.answers())
    return x.same.tolist(), x.winners.tolist(), x.features[:rows]


def _check_script(s: State, dice: Sequence[int], p: int, end: int) -> None:
    last = end + (p - s.turn_player - end + s.turn) % 4  # p's first turn at or after ``end``
    if len(dice) <= last - s.turn or min(dice) < 0 or max(dice) > 35:
        raise ValueError("Too few dice, or not an index into the 36 rolls")


def scripted(world: Game, seeds: Sequence[int], paths: Sequence[list[int]], p: int,
             end: int) -> tuple[list[int], np.ndarray]:
    """Finish one world after setup once per path, as ``SearchBot._advance`` would.

    Each 128-bit seed restarts the world's generator, which then shuffles the deck. Returns the winner of each path, -2 for a
    game still open, and one row of features for seat ``p`` per open game.
    """
    s, count, length = world.state, len(seeds), len(paths[0])
    if len(paths) != count or any(len(path) != length for path in paths):
        raise ValueError("Expected one equally long path per seed")
    for path in paths:
        _check_script(s, path, p, end)
    island, land = _island(s.board)
    packed, script = _pack_state(s), array("b", [x for path in paths for x in path])
    keys = array("I", b"".join(seed.to_bytes(16, "little") for seed in seeds))
    winners, features = array("i", bytes(4 * count)), np.empty((count, INPUT_SIZE), np.float32)
    rows = _LIB.scripted_rollouts(_at(packed), s.turn, s.max_turns, _at(island), land.ctypes.data, count, _at(keys),
                                  _at(script), length, p, end, _at(winners), features.ctypes.data)
    return winners.tolist(), features[:rows]


def sampled(view: PublicView, arms: Sequence[Arm], worlds: int, rng: Random, end: int, *,
            merge: bool = False) -> tuple[list[list[int]], list[list[int]], np.ndarray]:
    """``rollouts`` for the acting seat in ``worlds`` fresh worlds of its view, with one row of answers per world.

    ``rng`` ends where ``determinize(view, rng)`` and ``rng.getrandbits(128)`` for the dice, once per world, would leave it.
    """
    p = view.player
    if _dealt_early(view):
        from .search import determinize
        done = []
        for _ in range(worlds):
            world = determinize(view, rng)
            dice = Random(rng.getrandbits(128)).getstate()
            done.append(rollouts(world, arms, world.state.rng.getstate(), dice, p, end, merge=merge))
        same, winners, rows = zip(*done)
        return list(same), list(winners), np.concatenate(rows)
    (version, state, gauss), n = rng.getstate(), len(arms)
    island, land = _island(view.board)
    packed, stream, x = _pack_view(view), array("I", state), _Arms(arms, worlds)
    counts = _counts(view)
    rows = _LIB.dealt_rollouts(_at(packed), view.turn, view.max_turns, _at(counts), _at(stream), worlds, _at(island),
                               land.ctypes.data, *x.lines(), p, end, merge, *x.answers())
    rng.setstate((version, tuple(stream), gauss))
    split = lambda values: [values[i:i + n].tolist() for i in range(0, worlds * n, n)]
    return split(x.same), split(x.winners), x.features[:rows]


class Case(NamedTuple):
    """One way a trade could go, and what is played after it."""
    partner: int | None  # None if nobody trades
    terms: tuple[int, int, int, int]  # the card and number we give, then what we get
    arms: Sequence[Arm]
    player: int  # Arms are played until this seat's next main phase at or after ``end``.
    seats: Sequence[int]  # whose features to return


def traded(view: PublicView, cases: Sequence[Case], pledged: Sequence[tuple[int, int, int]], worlds: int, rng: Random,
           end: int) -> tuple[np.ndarray, np.ndarray]:
    """Play every case in ``worlds`` fresh worlds of what the acting seat knows, a main phase after the draft without an open offer.

    ``pledged`` names rivals and the cards (kind, number) they must hold. Returns a row per world with the winner of every arm,
    as in ``rollouts``, or -3 where a partner does not hold its cards. Then the features, by world, arm and seat.
    """
    if _dealt_early(view) or view.pending_offer is not None:
        raise ValueError("Expected a view after the draft without an open offer")
    bank, hands = list(view.bank), list(view.resource_counts)
    for q, card, n in pledged:
        bank[card] += n
        hands[q] -= n
    view = replace(view, bank=tuple(bank), resource_counts=tuple(hands))
    (version, state, gauss), arms = rng.getstate(), [arm for case in cases for arm in case.arms]
    island, land = _island(view.board)
    moves, starts, closes = array("h", [m for line, _ in arms for m in line]), array("i", [0]), bytes(c for _, c in arms)
    for line, _ in arms:
        starts.append(starts[-1] + len(line))
    table = array("i")
    for case in cases:
        table.extend((-1 if case.partner is None else case.partner, *case.terms, len(case.arms), case.player,
                      *case.seats, *[-1] * (4 - len(case.seats))))
    packed, counts, stream, promises = _pack_view(view), _counts(view), array("I", state), array("i", [x for y in pledged for x in y])
    winners = np.empty((worlds, len(arms)), np.int32)
    features = np.empty((worlds * sum(len(c.arms) * len(c.seats) for c in cases), INPUT_SIZE), np.float32)
    rows = _LIB.traded_rollouts(_at(packed), view.turn, view.max_turns, _at(counts), _at(stream), worlds, _at(island),
                                land.ctypes.data, view.player, end, len(pledged), _at(promises), len(cases), _at(table),
                                _at(moves), _at(starts), closes, winners.ctypes.data, features.ctypes.data)
    if rows < 0:
        raise ValueError(f"At most {MOST_ARMS} arms")
    rng.setstate((version, tuple(stream), gauss))
    return winners, features[:rows]


def turns(view: PublicView, limit: int, depth: int) -> tuple[list[tuple[int, ...]], np.ndarray] | None:
    """``turn_plans._reach`` for a main phase: each plan, and the network's inputs where it ends. None if there are too many."""
    if _LIB is None or view.num_players != 4 or depth > MOST_MOVES or limit < 2 or _dealt_early(view):
        return None
    island, land = _island(view.board)
    packed, counts, stream = _pack_view(view), _counts(view), array("I", _FIRST_STREAM)
    lines, sizes = array("h", bytes(2 * MOST_MOVES * limit)), array("i", bytes(4 * limit))
    features = np.empty((limit, INPUT_SIZE), np.float32)
    found = _LIB.reach(_at(packed), view.turn, view.max_turns, _at(counts), _at(stream), _at(island), land.ctypes.data,
                       view.player, limit, depth, _at(lines), _at(sizes), features.ctypes.data)
    if found < 0:
        return None
    return [tuple(lines[MOST_MOVES * i:MOST_MOVES * i + sizes[i]]) for i in range(found)], features[:found]


class Net:
    """The win values of ``rollout.predict`` for positions of one island. The last bits of a value can differ."""

    def __init__(self, weights: dict[str, np.ndarray]):
        w = weights
        self.hidden, self.inputs = w["first.weight"].shape
        self.middle, self.blocks = w["blocks.0.1.weight"].shape[0], sum(k.endswith(".1.weight") for k in w)
        parts = [w["first.weight"].T, w["first.bias"], w["production.weight"].T]
        for b in range(self.blocks):
            for layer in ("0", "1", "3"):
                x = w[f"blocks.{b}.{layer}.weight"]
                # Sixteen outputs of a layer lie together, for each input in turn.
                parts += [x.reshape(-1, 16, x.shape[1]).swapaxes(1, 2) if x.ndim == 2 else x, w[f"blocks.{b}.{layer}.bias"]]
        parts += [w["norm.weight"], w["norm.bias"], w["value.weight"][0], w["value.bias"]]
        self.packed = np.concatenate([np.ascontiguousarray(x, np.float32).ravel() for x in parts])

    @staticmethod
    def fits(weights: dict[str, np.ndarray]) -> bool:
        if _LIB is None or not _LIB.fast_net() or "norm.weight" not in weights or "blocks.0.1.weight" not in weights:
            return False
        middle, hidden = weights["blocks.0.1.weight"].shape
        return weights["first.weight"].shape == (hidden, INPUT_SIZE) and max(middle, hidden) <= 1024 and not (middle % 16 or hidden % 16)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x, out = np.ascontiguousarray(x, np.float32), np.empty(len(x), np.float32)
        if len(x):
            work = np.empty(6 * (2 * self.hidden + self.middle), np.float32)  # Other threads can call this at the same time.
            _LIB.net_values(self.packed.ctypes.data, self.inputs, self.hidden, self.middle, self.blocks, x.ctypes.data, len(x),
                            out.ctypes.data, work.ctypes.data)
        return out


def build(destination: Path = LIBRARY) -> None:
    """Compile with the newest Visual Studio on this computer. The library needs no other files."""
    finder = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    root = subprocess.run([finder, "-latest", "-products", "*", "-requires",
                           "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                          check=True, capture_output=True, text=True).stdout.strip()
    if not root:
        raise SystemExit("Visual Studio's C++ tools are not installed. The game works without this library.")
    with TemporaryDirectory() as folder:
        script = Path(folder) / "build.cmd"
        script.write_text(f'@call "{root}\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul || exit /b 1\n'
                          f'@cl /nologo /O2 /W4 /MT /fp:precise /DSOURCE=\\"{_digest()}\\" /LD "{SOURCE}" '
                          f'/Fe:"{Path(folder) / "out.dll"}"\n')
        subprocess.run(["cmd", "/c", str(script)], check=True, cwd=folder)
        destination.write_bytes((Path(folder) / "out.dll").read_bytes())
    if _open(destination) is None:
        raise SystemExit("The new library does not load")
    print(destination)


if __name__ == "__main__":
    build()
