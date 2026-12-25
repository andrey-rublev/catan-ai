"""Arena adapter for four-player checkpoints."""
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from catan.bots import HeuristicBot
from catan.engine import ACTION_SPACE_SIZE, Game, actions as A
from .encode import TO_ENGINE, decision
from .model import load_model
from .search import SearchBot
from .trading import TradeBot


class NeuralBot:
    name = "neural"

    def __init__(self, checkpoint: str | Path, device: str = "cpu", greedy: bool = True,
                 *, trades: bool = False):
        self.model = load_model(checkpoint, device)
        self.device = device
        self.greedy = greedy
        self.v5 = None
        self.negotiating: TradeBot | None = None
        if self.model.trades:
            self.v5 = TradeBot(self.model.cpu_weights(), self.model.search if greedy else None)
            self.rng = None if greedy else np.random.default_rng()
            return
        if greedy and trades and self.model.trade_search:
            weights, values = self.model.networks()
            self.negotiating = TradeBot(weights, self.model.search,
                                        trade_search=self.model.trade_search,
                                        trade_settings=self.model.trade_settings, values=values)
            self.planner = self.negotiating.planner
            self.trader = None
        else:
            self.trader = HeuristicBot() if trades else None
            weights, values = self.model.networks()
            self.planner = SearchBot(weights, self.model.search) if greedy and self.model.search else None
            if self.planner and values is not None:
                self.planner.use_values(values)

    @torch.inference_mode()
    def act(self, game: Game, legal_actions: Sequence[int]) -> int:
        if game.state.num_players != 4 or not len(legal_actions):
            raise ValueError("Expected a nonterminal four-player decision")
        if self.v5 is not None:
            return self.v5.choose(game, legal_actions, self.rng)[0]
        if self.negotiating is not None:
            return self.negotiating.act(game, legal_actions)
        if game.state.pending_offer is not None:
            if self.trader:
                return self.trader.act(game, legal_actions)
            return A.CANCEL if game.current_player == game.state.turn_player else A.DECLINE
        # Search also indexes 330-element arrays, so filter before dispatch.
        legacy = [i for i in legal_actions if i < ACTION_SPACE_SIZE]
        if not legacy:
            raise ValueError("No legacy move available")
        choice = self._legacy(game, legacy)
        if self.trader and choice == A.END_TURN and len(legacy) < len(legal_actions):
            candidate = self.trader.act(game, legal_actions)
            if candidate >= A.OFFER:
                return candidate
        return choice

    def _legacy(self, game: Game, legal_actions: Sequence[int]) -> int:
        if len(legal_actions) == 1:
            return int(legal_actions[0])
        if self.planner is not None:
            return self.planner.act(game, legal_actions)
        x, mask = decision(game)
        order = TO_ENGINE[game.current_player]
        if len(legal_actions) != mask.sum():
            allowed = set(legal_actions)
            mask &= [i in allowed for i in order]
        if not mask.any():
            raise ValueError("No legal action allowed")
        logits, _ = self.model(torch.as_tensor(x, device=self.device),
                               torch.as_tensor(mask, device=self.device))
        index = logits.argmax() if self.greedy else torch.distributions.Categorical(logits=logits).sample()
        return int(order[index.item()])
