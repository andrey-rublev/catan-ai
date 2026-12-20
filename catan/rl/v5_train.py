"""On-policy negotiation trajectories. Only the learner process imports torch."""
from collections import Counter
from concurrent.futures import Executor
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from catan.bots import STYLES, HeuristicBot
from catan.engine import Game, actions as A
from .encode import INPUT_SIZE
from .league import Player
from .trading import Experience, TradeBot, room_moves
from .train import save


@dataclass(frozen=True)
class Mix:
    current: float = .4
    past: float = .2
    styles: float = .4

    def __post_init__(self) -> None:
        weights = (self.current, self.past, self.styles)
        if min(weights) < 0 or not np.isclose(sum(weights), 1):
            raise ValueError("Opponent probabilities must be nonnegative and sum to one")

    def draw(self, rng: Random, champions: list[Player]) -> Player:
        roll = rng.random()
        if roll < self.current:
            return champions[-1]
        if roll < self.current + self.past:
            return rng.choice(champions[:-1])
        return Player(style=rng.choice(tuple(STYLES)))


@lru_cache(maxsize=16)
def _bot(player: Player) -> HeuristicBot | TradeBot:
    bot = player.build(player_trades=True)
    assert isinstance(bot, (HeuristicBot, TradeBot))
    return bot


def collect(seeds: range, learner: Player, champions: list[Player],
            mix: Mix) -> tuple[Counter, tuple[np.ndarray, ...] | None]:
    policy = _bot(learner)
    assert isinstance(policy, TradeBot) and policy.learned and policy.planner
    rows: list[Experience] = []
    outcomes = []
    counts = Counter()
    for seed in seeds:
        game = Game.new(seed=seed, player_trades=True)
        field = Random(f"field:{seed}")
        rng = np.random.default_rng(seed ^ (1 << 56))
        seat = seed % 4
        rivals = {p: mix.draw(field, champions) for p in range(4) if p != seat}
        counts.update(player.style or ("current" if player == champions[-1] else "past")
                      for player in rivals.values())
        while not game.is_over:
            moves = room_moves(game)
            p = game.current_player
            if len(moves) == 1:
                action = moves[0]
            elif p != seat:
                action = _bot(rivals[p]).act(game, moves)
            else:
                action, row = policy.choose(game, moves, rng)
                if row is not None:
                    rows.append(row)
                    counts[A.decode(action).kind.name] += 1
            game.step(action)
        counts["wins"] += int(game.winner == seat)
        outcomes.extend([float(game.winner == seat)] * (len(rows) - len(outcomes)))
    if not rows:
        return counts, None
    obs, bias, index, logp, value = zip(*rows)
    return counts, (np.stack(obs), np.stack(bias), np.asarray(index, np.int64),
                    np.asarray(logp, np.float32), np.asarray(value, np.float32),
                    np.asarray(outcomes, np.float32))


def train_generation(pool: Executor, workers: int, source: Path, learner: Player,
                     champions: list[Player], mix: Mix, seed: int, games: int,
                     path: Path, device: str, generation: int, epochs: int,
                     batch: int, lr: float) -> dict:
    """Clipped PPO on the trade decisions, with the final win as the return."""
    import torch
    from torch.distributions import Categorical
    from .model import load_model

    start = perf_counter()
    counts = Counter()
    chunks = []
    size = min(8, max(1, games // workers))
    jobs = [pool.submit(collect, range(seed + i, seed + min(i + size, games)),
                        learner, champions, mix) for i in range(0, games, size)]
    for job in jobs:
        result, chunk = job.result()
        counts.update(result)
        if chunk is not None:
            chunks.append(chunk)
    if not chunks:
        raise ValueError("No non-forced negotiations sampled")
    obs, bias, action, logp, value, outcome = (
        torch.from_numpy(np.concatenate(field)).to(device) for field in zip(*chunks))
    del jobs, chunks
    sampled = perf_counter()
    torch.manual_seed(seed)
    model = load_model(source, device).train().requires_grad_(False)
    params = [model.first.weight, model.policy.weight, model.policy.bias]
    for param in params:
        param.requires_grad_(True)
    optimizer = torch.optim.Adam(params, lr=lr)
    if generation > 1:
        optimizer.load_state_dict(torch.load(source, map_location="cpu", weights_only=True)["optimizer"])
    advantage = outcome - value
    advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-6)
    totals = torch.zeros(3, device=device)
    for _ in range(epochs):
        for ids in torch.randperm(len(obs), device=device).split(batch):
            offsets = bias[ids]
            logits, prediction = model(obs[ids], offsets.isfinite())
            logits[:, A.END_TURN] = 0
            dist = Categorical(logits=logits + offsets, validate_args=False)
            ratio = (dist.log_prob(action[ids]) - logp[ids]).exp()
            adv = advantage[ids]
            policy = -torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv).mean()
            mse = (prediction - outcome[ids]).square().mean()
            entropy = dist.entropy().mean()
            optimizer.zero_grad(set_to_none=True)
            (policy + .5 * mse - .005 * entropy).backward()
            # Adam without weight decay keeps these slices bit-identical.
            model.first.weight.grad[:, :INPUT_SIZE].zero_()
            model.policy.weight.grad[:A.ACTION_SPACE_SIZE].zero_()
            model.policy.bias.grad[:A.ACTION_SPACE_SIZE].zero_()
            torch.nn.utils.clip_grad_norm_(params, .5, error_if_nonfinite=True)
            optimizer.step()
            totals += torch.stack((policy, mse, entropy)).detach() * len(ids)
    loss, mse, entropy = (totals / (epochs * len(obs))).tolist()
    stats = dict(decisions=len(obs), counts=dict(counts), policy_loss=loss, value_mse=mse,
                 entropy=entropy, play_seconds=sampled - start, train_seconds=perf_counter() - sampled)
    save(dict(model=model.cpu().state_dict(), hidden=model.hidden, arch=model.arch,
              search=asdict(model.search), optimizer=optimizer.state_dict(), update=generation,
              training=stats), path)
    return stats
