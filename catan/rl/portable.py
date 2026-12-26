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
from .rollout import Weights, check_values, predict
from .search import DraftOpeningSearch, SearchConfig, load_config
from .trader_install_config import HARD_ORDER, trade_mode, trade_settings
from .trading import TradeBot

PORTABLE = Path(HARD_ORDER[0]) / "hard.npz"
SOURCE = Path("checkpoints") / PORTABLE.with_name("best.pt")
VALUES = "values/"  # Prefix of a separate value network's arrays.


def export(checkpoint: Path, destination: Path) -> None:
    from .model import load_model

    if destination.suffix != ".npz":
        raise ValueError("Expected a .npz destination")
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    model = load_model(checkpoint)
    if model.trades or not model.search:
        raise ValueError("Expected a legacy policy with search")
    destination.parent.mkdir(parents=True, exist_ok=True)
    weights, values = model.networks()
    np.savez(destination, **weights, **{VALUES + k: v for k, v in (values or {}).items()})
    # Version 2 adds a value network, version 3 also requires the learned draft.
    version = 3 if isinstance(model.search, DraftOpeningSearch) else 2 if values is not None else 1
    metadata = dict(version=version, source=checkpoint.parent.name, source_sha256=digest,
                    weights_sha256=sha256(destination.read_bytes()).hexdigest(),
                    search=asdict(model.search), trade_search=model.trade_search)
    if model.trade_settings is not None:
        metadata["trade_settings"] = model.trade_settings
    destination.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n",
                                                encoding="utf-8")


class PortableModel:
    """Provide the same inputs to the planner and coach as the CPU checkpoint."""
    trades = False

    def __init__(self, path: Path):
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if meta["version"] not in (1, 2, 3) or sha256(path.read_bytes()).hexdigest() != meta["weights_sha256"]:
            raise ValueError("Invalid portable model or mismatched manifest")
        self.trade_settings = trade_settings(meta)
        self.search = load_config(meta["search"])
        if isinstance(self.search, DraftOpeningSearch) != (meta["version"] == 3):
            raise ValueError("The manifest and the draft coefficients disagree")
        self.trade_search = trade_mode(meta.get("trade_search"))
        with np.load(path, allow_pickle=False) as data:
            arrays = dict(data)
        self.weights = {k: v for k, v in arrays.items() if not k.startswith(VALUES)}
        values = {k.removeprefix(VALUES): v for k, v in arrays.items() if k.startswith(VALUES)}
        if bool(values) != (meta["version"] >= 2):
            raise ValueError("The manifest and the value network disagree")
        self.values = check_values(values, self.weights) if values else None
        # Fail during seat selection if the engine and exported network disagree.
        predict(self.weights, np.zeros((1, INPUT_SIZE), np.float32),
                np.ones((1, ACTION_SPACE_SIZE), bool))

    def networks(self) -> tuple[Weights, Weights | None]:
        return self.weights, self.values

    def cpu_weights(self) -> Weights:
        if self.values is not None:
            raise ValueError("This model has a separate value network. Use networks()")
        return self.weights


class PortableBot:
    name = "neural"

    def __init__(self, path: str | Path, *, trades: bool = True):
        self.model = PortableModel(Path(path))
        weights, values = self.model.networks()
        self.trader = TradeBot(weights, self.model.search, values=values,
                               trade_search=self.model.trade_search if trades else None,
                               trade_settings=self.model.trade_settings if trades else None)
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
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.checkpoint.with_name("hard.npz")
    export(args.checkpoint, output)
    print(output, output.with_suffix(".json"))


if __name__ == "__main__":
    main()
