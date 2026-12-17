from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ImitationConfig:
    games: int = 200000
    shard_games: int = 32
    jitter_prob: float = 0.2
    validation_fraction: float = 0.02
    epochs: int = 12
    patience: int = 2
    batch_size: int = 4096
    lr: float = 0.001
    teacher: str | None = None
    distill: float = 0.
    choices_only: bool = False

    def __post_init__(self) -> None:
        if not 0 <= self.distill <= 1 or (self.distill and not self.teacher):
            raise ValueError("Distillation requires a teacher and weight in [0, 1]")
        if min(self.games, self.shard_games, self.epochs, self.patience, self.batch_size, self.lr) <= 0:
            raise ValueError("Imitation sizes and learning rate must be positive")
        if not 0 <= self.jitter_prob <= 1 or not 0 < self.validation_fraction < 1:
            raise ValueError("Invalid jitter probability or validation fraction")


@dataclass(frozen=True)
class Config:
    updates: int = 10000
    ppo_hours: float = 0.
    workers: int = 28
    games_per_worker: int = 6
    max_turns: int = 500
    seed: int = 42
    device: str = "auto"
    hidden: int = 256
    blocks: int = 0
    final_games: int = 0
    publish: bool = True
    final_seed: int = 3_100_000_000
    search: dict | None = None
    lr: float = 0.0003
    epochs: int = 4
    batch_size: int = 2048
    gamma: float = 1.0
    gae_lambda: float = 0.98
    clip: float = 0.2
    entropy: float = 0.01
    value_coef: float = 0.5
    shaping: float = 0.02
    anneal_updates: int = 2000
    heuristic_prob: float = 0.2
    past_prob: float = 0.25
    pool_size: int = 8
    snapshot_every: int = 50
    eval_every: int = 25
    eval_games: int = 80
    init_checkpoint: str | None = None
    warmup_updates: int = 0
    bc_kl_coef: float = 0.0
    bc_kl_anneal_updates: int = 0
    imitation: ImitationConfig = ImitationConfig()

    def __post_init__(self) -> None:
        if min(self.blocks, self.ppo_hours) < 0 or self.final_games < 0 or self.final_games % 4:
            raise ValueError("Invalid residual depth or unbalanced final evaluation")
        if self.final_games:
            if not self.eval_every or self.updates < self.eval_every:
                raise ValueError("Final selection needs scheduled PPO evaluations")
            for start, length in ((1_000_000_000, self.eval_games), (self.seed, self.imitation.games)):
                if self.final_seed < start + length and self.final_seed + 2 * self.final_games > start:
                    raise ValueError("Final seeds overlap generation or training evaluations")
        if min(self.workers, self.games_per_worker, self.max_turns, self.updates, self.hidden,
               self.epochs, self.batch_size, self.snapshot_every, self.pool_size,
               self.eval_games, self.lr) <= 0:
            raise ValueError("Sizes, intervals and learning rate must be positive")
        if min(self.eval_every, self.anneal_updates, self.shaping, self.entropy) < 0:
            raise ValueError("Negative interval or bonus")
        if not (0 <= self.gamma <= 1 and 0 <= self.gae_lambda <= 1 and 0 < self.clip < 1):
            raise ValueError("Invalid PPO hyperparameters")
        if min(self.heuristic_prob, self.past_prob) < 0 or self.heuristic_prob + self.past_prob > 1:
            raise ValueError("Invalid league probabilities")
        if self.eval_games % 4:
            raise ValueError("Use a multiple of four games for seat balance")
        if min(self.warmup_updates, self.bc_kl_coef, self.bc_kl_anneal_updates) < 0:
            raise ValueError("Negative warmup or KL parameter")
        if self.bc_kl_coef and not self.init_checkpoint:
            raise ValueError("BC regularization requires init_checkpoint")

    def learning_rate(self, update: int) -> float:
        return self.lr * min(1., update / self.warmup_updates) if self.warmup_updates else self.lr

    def kl_weight(self, update: int) -> float:
        if not self.bc_kl_anneal_updates:
            return self.bc_kl_coef
        return self.bc_kl_coef * max(0., 1 - (update - 1) / self.bc_kl_anneal_updates)

    def bonus(self, update: int) -> float:
        return self.shaping * max(0, 1 - (update - 1) / self.anneal_updates) if self.anneal_updates else 0.0

    @classmethod
    def read(cls, path: str | Path) -> "Config":
        options = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if "imitation" in options:
            options["imitation"] = ImitationConfig(**options["imitation"])
        return cls(**options)
