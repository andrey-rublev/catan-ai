"""Searched self-play shards and supervised updates for expert iteration."""
from collections.abc import Callable
from concurrent.futures import Executor
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from catan.bots import HeuristicBot
from catan.engine import Game
from .encode import TO_ENGINE
from .league import Player
from .search import SearchBot, SearchConfig
from .train import save
from .tree import plan


@dataclass(frozen=True)
class Sampling:
    games: int
    shard: int
    mixed: float
    noise: float
    explore: float
    search: SearchConfig


@lru_cache(maxsize=4)
def _bot(player: Player) -> HeuristicBot | SearchBot:
    return player.build()


def _shard(path: Path, seeds: range, learner: Player, opponents: tuple[Player, ...],
           cfg: Sampling) -> int:
    if path.exists():
        with np.load(path) as data:
            return len(data["outcome"])
    teacher = _bot(learner)
    assert isinstance(teacher, SearchBot)
    rows, outcomes, seats = [], [], []
    for seed in seeds:
        game = Game.new(seed=seed)
        rng = np.random.default_rng(seed ^ (1 << 55))
        # Keep the search stream independent of the real engine seed.
        start = len(rows)
        field = {}
        if rng.random() < cfg.mixed:
            for i, opponent in zip(rng.permutation(4), opponents):
                field[i] = _bot(opponent)
        while not game.is_over:
            moves = game.legal_actions()
            p = game.current_player
            if len(moves) == 1:
                action = moves[0]
            elif p in field:
                action = field[p].act(game, moves)
            else:
                choice = plan(teacher, game.state.public_view(p), moves,
                              noise=cfg.noise, explore=rng)
                rows.append(choice)
                seats.append(p)
                action = choice.action
                if rng.random() < cfg.explore:
                    action = int(TO_ENGINE[p, rng.choice(len(choice.target), p=choice.target)])
            game.step(action)
        outcomes.extend(float(p == game.winner) for p in seats[start:])
    _, obs, masks, targets = zip(*rows)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, obs=np.stack(obs), mask=np.stack(masks),
                            target=np.stack(targets), seat=np.asarray(seats, np.uint8),
                            outcome=np.asarray(outcomes, np.float32))
    tmp.replace(path)
    return len(rows)


def generate(pool: Executor, path: Path, seed: int, champion: Player,
             opponents: tuple[Player, ...], cfg: Sampling, elapsed: float,
             progress: Callable[[], None]) -> dict:
    path.mkdir(parents=True, exist_ok=True)
    learner = Player(champion.weights, cfg.search)
    start = perf_counter()
    tasks = [pool.submit(_shard, path / f"{i:06}.npz",
                         range(seed + i, seed + min(cfg.games, i + cfg.shard)),
                         learner, opponents, cfg)
             for i in range(0, cfg.games, cfg.shard)]
    rows = 0
    for n, task in enumerate(tasks, 1):
        rows += task.result()
        if n % 32 == 0 or n == len(tasks):
            progress()
            print(f"self-play shards {n}/{len(tasks)} choices={rows}", flush=True)
    seconds = elapsed + perf_counter() - start
    return dict(decisions=rows, play_seconds=seconds,
                games_hour=3600 * cfg.games / seconds)


def learn(source: Path, path: Path, shards: list[Path], generation: int,
          device: str, serving: SearchConfig, *, epochs: int, batch: int, lr: float,
          value_weight: float) -> dict:
    import torch
    from torch.nn import functional as F
    from .model import load_model

    start = perf_counter()
    torch.manual_seed(generation)
    rng = np.random.default_rng(generation)
    model = load_model(source, device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.001)
    sums = torch.zeros(2, device=device)
    count = 0
    for _ in range(epochs):
        rng.shuffle(shards)
        for shard in shards:
            with np.load(shard) as data:
                inputs = [torch.from_numpy(data[k]).to(device)
                          for k in ("obs", "mask", "target", "outcome")]
            for indices in torch.randperm(len(inputs[0]), device=device).split(batch):
                x, mask, target, outcome = (t[indices] for t in inputs)
                logits, value = model(x, mask)
                # Finite sentinels avoid zero times -inf with soft labels.
                policy = F.cross_entropy(logits.masked_fill(~mask, -1e9), target)
                mse = F.mse_loss(value, outcome)
                loss = policy + value_weight * mse
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                sums += torch.stack((policy.detach(), mse.detach())) * len(indices)
                count += len(indices)
    ce, mse = (sums / count).tolist()
    stats = dict(policy_ce=ce, value_mse=mse, examples=count, train_seconds=perf_counter() - start)
    save(dict(model=model.cpu().state_dict(), hidden=model.hidden, arch=model.arch,
              search=asdict(serving), update=generation, training=stats), path)
    return stats
