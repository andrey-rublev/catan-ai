"""Optional trained and baseline opponents. Missing modules never prevent play."""
from collections.abc import Iterator
from dataclasses import replace
from importlib import import_module
from operator import index
from pathlib import Path
from random import Random
from stat import S_ISREG
import sys
from typing import Any, Literal

from catan.engine import Game, actions as A, decode
from catan.rl.trader_install_config import HARD_ORDER

CHECKPOINTS = (Path(__file__).resolve().parents[2] / "checkpoints"
               if getattr(sys, "frozen", False) else Path("checkpoints"))
Seat = Literal["human", "random", "heuristic", "neural", "expert", "city", "road", "army", "port", "raider"]

TRAINED = ("neural", "expert")
# With player trades, Expert is Hard with a search for its own offers, too slow for Hard's 50 ms (docs/offers.md).
# Without them it is Hard with a larger budget for comparing whole turns (docs/deep_turns.md).
EXPERT = dict(plan_limit=400, plan_keep=16, plan_worlds=16, plan_final=64)


def _readable(path: Path, root: Path, suffix: str = ".pt") -> bool:
    """A checkpoint can be visible to stat() but denied at open time."""
    try:
        target = path.resolve()
        if target.suffix != suffix or not target.is_relative_to(root):
            return False
        info = target.stat()
        if not S_ISREG(info.st_mode):
            return False
        with target.open("rb"):
            return True
    except OSError:
        return False


def models() -> list[str]:
    """Only offer local files that the server would accept for a neural seat."""
    root = CHECKPOINTS.resolve()
    return sorted(p.as_posix() for p in CHECKPOINTS.rglob("*.pt")
                  if _readable(p, root))


def candidates(path: str | None = None) -> Iterator[Path]:
    """Try both formats of each release before moving to an older one."""
    root = CHECKPOINTS.resolve()
    if path:
        explicit = Path(path)
        if _readable(explicit, root):
            yield explicit.resolve()
            # Preserve portable recovery if a valid override cannot load torch.
            yield from (p for p in candidates() if p.suffix == ".npz")
        return
    for name in HARD_ORDER:
        folder = root / name
        model = folder / "best.pt"
        if _readable(model, root):
            yield model
        portable = folder / "hard.npz"
        if (_readable(portable, root, ".npz")
                and _readable(portable.with_suffix(".json"), root, ".json")):
            yield portable
    # Older custom installations may have only a local best.pt.
    known = {root / name for name in HARD_ORDER}
    for model in sorted(root.rglob("best.pt")):
        if model.parent not in known and _readable(model, root):
            yield model


def checkpoint(path: str | None) -> Path:
    for model in candidates(path):
        if model.suffix == ".pt":
            return model
    raise ValueError("Expected a readable local checkpoint")


def portable_checkpoint() -> Path | None:
    return next((p for p in candidates() if p.suffix == ".npz"), None)


class Policy:
    def __init__(self, kind: str, path: str | None, *, trades: bool = False, seats: int = 4):
        self.kind = kind
        self.seats = seats
        self.backend: str | None = None
        self.trades = trades
        self.bot: Any = None
        self.rng = Random()
        if kind in ("city", "road", "army", "port", "raider"):
            from catan.bots.styles import STYLES
            self.bot = STYLES[kind](trades=trades)
            return
        if kind in TRAINED:
            self._load(candidates(path))
            return
        self.baseline()

    def _load(self, files: Iterator[Path]) -> None:
        for file in files:
            try:
                if file.suffix == ".pt":
                    self.bot = import_module("catan.rl.agent").NeuralBot(
                        str(file), device="cpu", trades=self.trades)
                    self.backend = "torch"
                else:
                    from catan.rl.portable import PortableBot
                    self.bot = PortableBot(file, trades=self.trades)
                    self.backend = "portable"
                if self.kind == "expert":
                    self._deepen()
                if self.seats < 4:
                    self.bot = import_module("catan.rl.empty_seats").EmptySeats(self.bot)
                return
            except Exception:
                # A readable file can still be corrupt or require unavailable torch.
                continue
        self.kind = "heuristic"
        self.backend = None
        self.baseline()

    def _deepen(self) -> None:
        from catan.rl.search import TurnSearch
        planner = getattr(self.bot, "planner", None)
        trader = getattr(self.bot, "negotiating", None) or getattr(self.bot, "trader", None)
        if planner is None or not isinstance(planner.config, TurnSearch):
            self.kind = "neural"  # This model compares no whole turns, so it plays as Hard.
        elif self.trades and getattr(trader, "negotiator", None):
            from catan.rl import native
            from catan.rl.offers import search_offers
            if native.ready(planner):
                search_offers(trader)
            else:
                self.kind = "neural"  # Without the compiled library the search would be far too slow.
        else:
            planner.config = replace(planner.config, **EXPERT)
            planner.leaves = planner.ranker = None  # Hard's shortcuts, if it has any

    def load_portable(self) -> None:
        self._load(p for p in candidates() if p.suffix == ".npz")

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
            legal = [i for i in legal if not A.OFFER <= i < A.DECLINE]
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
            if self.kind in TRAINED:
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
