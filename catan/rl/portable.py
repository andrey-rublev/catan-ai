"""Export with torch on the build machine. Play with the NumPy search workers."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from catan.engine import ACTION_SPACE_SIZE, Game
from .encode import INPUT_SIZE
from .rollout import Weights, predict
from .search import SearchConfig
from .trading import TradeBot

SOURCE = Path("checkpoints/v3a-combined/best.pt")
PORTABLE = Path("v3a-combined/hard.npz")


def export(checkpoint: Path, destination: Path) -> None:
    from .model import load_model

    if destination.suffix != ".npz":
        raise ValueError("Expected a .npz destination")
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    model = load_model(checkpoint)
    if model.trades or not model.search:
        raise ValueError("Expected a legacy policy with search, like v3a-combined")
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez(destination, **model.cpu_weights())
    metadata = dict(version=1, source=checkpoint.parent.name, source_sha256=digest,
                    weights_sha256=sha256(destination.read_bytes()).hexdigest(),
                    search=asdict(model.search))
    destination.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n",
                                                encoding="utf-8")


class PortableModel:
    """Provide the same inputs to the planner and coach as the CPU checkpoint."""
    trades = False

    def __init__(self, path: Path):
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if meta["version"] != 1 or sha256(path.read_bytes()).hexdigest() != meta["weights_sha256"]:
            raise ValueError("Invalid portable model or mismatched manifest")
        self.search = SearchConfig(**meta["search"])
        with np.load(path, allow_pickle=False) as data:
            self.weights = dict(data)
        # Fail during seat selection if the engine and exported network disagree.
        predict(self.weights, np.zeros((1, INPUT_SIZE), np.float32),
                np.ones((1, ACTION_SPACE_SIZE), bool))

    def cpu_weights(self) -> Weights:
        return self.weights


class PortableBot:
    name = "neural"

    def __init__(self, path: str | Path, *, trades: bool = True):
        self.model = PortableModel(Path(path))
        self.trader = TradeBot(self.model.cpu_weights(), self.model.search)
        self.planner = self.trader.planner
        self.trades = trades

    def act(self, game: Game, legal_actions: Sequence[int]) -> int:
        if game.state.num_players != 4 or not len(legal_actions):
            raise ValueError("Expected a nonterminal four-player decision")
        if self.trades:
            return self.trader.act(game, legal_actions)
        assert self.planner is not None
        return self.planner.act(game, legal_actions)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=Path("checkpoints") / PORTABLE)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
    print(args.output, args.output.with_suffix(".json"))


if __name__ == "__main__":
    main()
