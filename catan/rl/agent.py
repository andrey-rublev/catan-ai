"""Arena adapter for four-player checkpoints."""
from pathlib import Path
from typing import Sequence

import torch

from catan.engine import Game
from .encode import TO_ENGINE, decision
from .model import load_model
from .search import SearchBot


class NeuralBot:
    name = "neural"

    def __init__(self, checkpoint: str | Path, device: str = "cpu", greedy: bool = True):
        self.model = load_model(checkpoint, device)
        self.device = device
        self.greedy = greedy
        self.planner = (SearchBot(self.model.cpu_weights(), self.model.search)
                        if greedy and self.model.search else None)

    @torch.inference_mode()
    def act(self, game: Game, legal_actions: Sequence[int]) -> int:
        if game.state.num_players != 4 or not len(legal_actions):
            raise ValueError("Expected a nonterminal four-player decision")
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
