"""Optional trained and baseline opponents. Missing modules never prevent play."""
from importlib import import_module
from operator import index
from pathlib import Path
from random import Random
from stat import S_ISREG
import sys
from typing import Any, Literal

from catan.engine import ACTION_SPACE_SIZE, Game, decode

CHECKPOINTS = (Path(__file__).resolve().parents[2] / "checkpoints"
               if getattr(sys, "frozen", False) else Path("checkpoints"))
Seat = Literal["human", "random", "heuristic", "neural", "city", "road", "army", "port", "raider"]


def _readable_mtime(path: Path, root: Path) -> int | None:
    """A checkpoint can be visible to stat() but denied at open time."""
    try:
        target = path.resolve()
        if target.suffix != ".pt" or not target.is_relative_to(root):
            return None
        info = target.stat()
        if not S_ISREG(info.st_mode):
            return None
        with target.open("rb"):
            return info.st_mtime_ns
    except OSError:
        return None


def models() -> list[str]:
    """Only offer local files that the server would accept for a neural seat."""
    root = CHECKPOINTS.resolve()
    return sorted(p.as_posix() for p in CHECKPOINTS.rglob("*.pt")
                  if _readable_mtime(p, root) is not None)


def checkpoint(path: str | None) -> Path:
    root = CHECKPOINTS.resolve()
    if path:
        file = Path(path)
        if _readable_mtime(file, root) is None:
            raise ValueError("Expected a readable local checkpoint")
        return file.resolve()
    newest = None
    for candidate in root.rglob("best.pt"):
        modified = _readable_mtime(candidate, root)
        if modified is not None and (newest is None or modified > newest[0]):
            newest = modified, candidate
    if newest is None:
        raise ValueError("No readable local best checkpoint")
    return newest[1]


def portable_checkpoint() -> Path | None:
    from catan.rl.portable import PORTABLE
    file = CHECKPOINTS / PORTABLE
    return file if file.is_file() and file.with_suffix(".json").is_file() else None


class Policy:
    def __init__(self, kind: str, path: str | None, *, trades: bool = False):
        self.kind = kind
        self.backend: str | None = None
        self.trades = trades
        self.bot: Any = None
        self.rng = Random()
        if kind in ("city", "road", "army", "port", "raider"):
            from catan.bots.styles import STYLES
            self.bot = STYLES[kind](trades=trades)
            return
        if kind == "neural":
            try:
                model = checkpoint(path)
            except (OSError, ValueError):
                # An explicit missing or disallowed path must not select a different file.
                if path:
                    self.kind = "heuristic"
                    self.baseline()
                    return
            else:
                try:
                    self.bot = import_module("catan.rl.agent").NeuralBot(
                        str(model), device="cpu", trades=trades)
                    self.backend = "torch"
                    return
                except Exception:
                    pass
            self.load_portable()
            return
        self.baseline()

    def load_portable(self) -> None:
        try:
            file = portable_checkpoint()
            if file:
                from catan.rl.portable import PortableBot
                self.bot = PortableBot(file, trades=self.trades)
                self.backend = "portable"
                return
        except Exception:
            pass
        self.kind = "heuristic"
        self.backend = None
        self.baseline()

    @property
    def search(self) -> bool:
        return getattr(getattr(self.bot, "v5", None) or self.bot, "planner", None) is not None

    def baseline(self) -> None:
        name = "RandomBot" if self.kind == "random" else "HeuristicBot"
        for module in ("catan.bots", "catan.bots." + self.kind,
                       "catan.bots." + self.kind + "_bot"):
            try:
                self.bot = getattr(import_module(module), name)()
                return
            except Exception:
                continue

    def choose(self, game: Game) -> int:
        legal = game.legal_actions()
        s = game.state
        # Let players establish their opening before interrupting with AI offers.
        # Uniform sampling over 80 offers would also swamp Easy's build choices.
        if s.pending_offer is None and (self.kind == "random" or s.turn <= 3 * s.num_players):
            legal = [i for i in legal if i < ACTION_SPACE_SIZE]
        if len(legal) == 1:
            return legal[0]
        if self.bot is not None:
            try:
                choice = index(self.bot.act(game.clone(), legal.copy()))
                if choice in legal:
                    return choice
            except Exception:
                pass
            self.bot = None
            if self.backend == "torch":
                self.load_portable()
                return self.choose(game)
            if self.kind == "neural":
                self.backend = None
                self.kind = "heuristic"
                self.baseline()
                return self.choose(game)
        if self.kind == "random":
            return self.rng.choice(legal)
        return fallback(game, legal, self.rng)


def fallback(game: Game, legal: list[int], rng: Random) -> int:
    """Prefer high-production sites, upgrade, then trade toward the next build."""
    v = game.state.public_view(game.current_player)
    board = v.board
    hand = v.resources
    costs = ((0, 0, 0, 2, 3), (1, 1, 1, 1, 0), (0, 0, 1, 1, 1), (1, 1, 0, 0, 0))

    def score(i: int) -> float:
        kind, a, b = decode(i)
        k = kind.name
        if k == "OFFER":
            return -1
        if k in ("DECLINE", "CANCEL"):
            return 100
        if k in ("BUILD_SETTLEMENT", "BUILD_CITY"):
            tiles = board.vertex_tiles[a]
            return ((90 if k == "BUILD_CITY" else 60)
                    + sum(max(0, 6 - abs(7 - board.numbers[t])) for t in tiles)
                    + len({board.resources[t] for t in tiles}))
        if k == "TRADE":
            rate = v.trade_rates[v.player][a]
            for j, cost in enumerate(costs):
                if hand[a] - rate >= cost[a] and hand[b] < cost[b]:
                    return 20 - j - sum(max(0, c - h) for c, h in zip(cost, hand))
            return -1
        if k == "MOVE_ROBBER":
            return ((10 + v.visible_vp[b] if b >= 0 else 0)
                    - 20 * any(v.owners[x] == v.player for x in board.tile_vertices[a]))
        if k == "DISCARD":
            return hand[a]
        if k == "PLAY_YEAR_OF_PLENTY":
            return 35 - hand[a] - (hand[b] if b >= 0 else 0)
        return {"ROLL": 50, "BUY_DEV": 25, "BUILD_ROAD": 8, "END_TURN": 0}.get(k, 32)

    return max(legal, key=lambda i: score(i) + rng.random())
