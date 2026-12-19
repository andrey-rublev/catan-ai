"""Searched self-play shards and supervised updates for expert iteration."""
from collections.abc import Callable
from concurrent.futures import Executor
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from catan.bots import HeuristicBot
from catan.engine import Game
from .encode import TO_ENGINE, decision
from .league import Player
from .search import SearchBot, SearchConfig
from .train import save
from .tree import Choice, plan

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class Sampling:
    games: int
    shard: int
    mixed: float
    noise: float
    explore: float
    search: SearchConfig

    def __post_init__(self) -> None:
        if not self.search.worlds and (self.noise or self.explore):
            raise ValueError("Rollout distillation uses the deterministic serving action")


def teach(bot: SearchBot, game: Game, moves: list[int], noise: float,
          rng: np.random.Generator) -> Choice:
    """Only tree search defines a soft distribution. Imitate actual rollout decisions."""
    p = game.current_player
    if bot.config.worlds:
        return plan(bot, game.state.public_view(p), moves, noise=noise, explore=rng)
    action = bot.act(game, moves)
    x, mask = decision(game)
    return Choice(action, x, mask, (TO_ENGINE[p] == action).astype(np.float32))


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
                choice = teach(teacher, game, moves, cfg.noise, rng)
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


def anchored_loss(logits: "Tensor", target: "Tensor", mask: "Tensor",
                  anchor: "Tensor | None") -> tuple["Tensor", "Tensor"]:
    """Return CE and forward KL(champion || student), averaged per choice."""
    from torch.nn import functional as F
    logp = logits.masked_fill(~mask, -1e9).log_softmax(-1)
    ce = -(target * logp).sum(-1).mean()
    if anchor is None:
        return ce, ce.new_zeros(())
    reference = anchor.detach().masked_fill(~mask, -1e9).log_softmax(-1)
    return ce, F.kl_div(logp, reference, reduction="batchmean", log_target=True)


def learn(source: Path, path: Path, shards: list[Path], generation: int,
          device: str, serving: SearchConfig, *, epochs: int, batch: int, lr: float,
          value_weight: float, kl_weight: float = 0., validation: tuple[Path, ...] = (),
          max_kl: float | None = None) -> dict:
    import torch
    from torch.nn import functional as F
    from .model import load_model

    start = perf_counter()
    torch.manual_seed(generation)
    rng = np.random.default_rng(generation)
    if not shards or set(shards).intersection(validation) or (max_kl is not None and not validation):
        raise ValueError("Expected training shards and a disjoint validation set for KL stopping")
    model = load_model(source, device).train()
    anchor = load_model(source, device).requires_grad_(False) if kl_weight or validation else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.001)

    def epoch(files: list[Path] | tuple[Path, ...], train: bool) -> tuple[list[float], int]:
        model.train(train)
        sums = torch.zeros(3, device=device)
        count = 0
        for shard in files:
            with np.load(shard) as data:
                inputs = [torch.from_numpy(data[k]).to(device)
                          for k in ("obs", "mask", "target", "outcome")]
            order = torch.randperm if train else torch.arange
            for indices in order(len(inputs[0]), device=device).split(batch):
                x, mask, target, outcome = (t[indices] for t in inputs)
                logits, value = model(x, mask)
                reference = anchor(x, mask)[0] if anchor is not None else None
                policy, kl = anchored_loss(logits, target, mask, reference)
                mse = F.mse_loss(value, outcome)
                if train:
                    loss = policy + value_weight * mse + kl_weight * kl
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                sums += torch.stack((policy.detach(), mse.detach(), kl.detach())) * len(indices)
                count += len(indices)
        return (sums / count).tolist(), count

    @torch.no_grad()
    def validate() -> tuple[float, list[float]]:
        metrics, _ = epoch(validation, False)
        ce, mse, kl = metrics
        return ce + value_weight * mse + kl_weight * kl, metrics

    best_epoch, count = 0, 0
    if validation:
        best, metrics = validate()
        initial = best
        snapshot = anchor.state_dict()
    for i in range(1, epochs + 1):
        rng.shuffle(shards)
        (ce, mse, kl), rows = epoch(shards, True)
        count += rows
        if validation:
            score, current = validate()
            print(f"epoch={i} validation={score:.6f} kl={current[2]:.6f}", flush=True)
            if score >= best or (max_kl is not None and current[2] > max_kl):
                break
            best, metrics = score, current
            snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}
        best_epoch = i
    stats = dict(policy_ce=ce, value_mse=mse, train_kl=kl, examples=count, best_epoch=best_epoch,
                 train_seconds=perf_counter() - start)
    if validation:
        model.load_state_dict(snapshot)
        stats.update(val_before=initial, val_loss=best, val_ce=metrics[0], val_mse=metrics[1],
                     val_kl=metrics[2], last_kl=current[2])
    save(dict(model=model.cpu().state_dict(), hidden=model.hidden, arch=model.arch,
              search=asdict(serving), update=generation, training=stats), path)
    return stats
