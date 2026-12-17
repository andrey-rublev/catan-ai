"""Optional trained and baseline opponents. Missing modules never prevent play."""
from importlib import import_module
from operator import index
from pathlib import Path
from random import Random
from typing import Any

from catan.engine import Game, decode

CHECKPOINTS = Path("checkpoints")


def models() -> list[str]:
    """Only offer local files that the server would accept for a neural seat."""
    root = CHECKPOINTS.resolve()
    return sorted(p.as_posix() for p in CHECKPOINTS.rglob("*.pt")
                  if p.is_file() and p.resolve().is_relative_to(root))


def checkpoint(path: str | None) -> Path:
    root = CHECKPOINTS.resolve()
    if path:
        file = Path(path).resolve()
        if not file.is_relative_to(root) or file.suffix != ".pt" or not file.is_file():
            raise ValueError("Expected a local checkpoint")
        return file
    return max((p for p in root.rglob("best.pt") if p.is_file() and p.resolve().is_relative_to(root)),
               key=lambda p: p.stat().st_mtime_ns)


class Policy:
    def __init__(self, kind: str, path: str | None):
        self.kind = kind
        self.bot: Any = None
        self.rng = Random()
        if kind == "neural":
            try:
                model = checkpoint(path)
                self.bot = import_module("catan.rl.agent").NeuralBot(str(model), device="cpu")
                return
            except Exception:
                self.kind = "heuristic"
        self.baseline()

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
        if self.bot is not None:
            try:
                choice = index(self.bot.act(game.clone(), legal.copy()))
                if choice in legal:
                    return choice
            except Exception:
                pass
            self.bot = None
            if self.kind == "neural":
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
