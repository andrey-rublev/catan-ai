"""Masked, clipped PPO on complete seat trajectories."""
import torch
from torch import Tensor
from torch.distributions import Categorical

from .config import Config
from .model import PolicyValue


def masked_kl(logits: Tensor, reference: Tensor, mask: Tensor) -> Tensor:
    """Mean KL(teacher || learner). Avoid subtracting two masked -infinities."""
    ref = reference.detach().masked_fill(~mask, -torch.inf).log_softmax(-1)
    current = logits.masked_fill(~mask, -torch.inf).log_softmax(-1)
    delta = ref.masked_fill(~mask, 0.) - current.masked_fill(~mask, 0.)
    return (ref.exp() * delta).sum(-1).mean().clamp_min(0.)


def loss(model: PolicyValue, cfg: Config, x: Tensor, mask: Tensor, action: Tensor,
         old_logp: Tensor, advantage: Tensor, returns: Tensor,
         reference: Tensor | None = None, kl_coef: float = 0.) -> tuple[Tensor, ...]:
    logits, value = model(x, mask)
    dist = Categorical(logits=logits, validate_args=False)
    ratio = (dist.log_prob(action) - old_logp).exp()
    clipped = ratio.clamp(1 - cfg.clip, 1 + cfg.clip)
    policy = -torch.minimum(ratio * advantage, clipped * advantage).mean()
    critic = (returns - value).square().mean()
    entropy = dist.entropy().mean()
    total = policy + cfg.value_coef * critic - cfg.entropy * entropy
    if reference is None:
        return total, critic, entropy
    kl = masked_kl(logits, reference, mask)
    return total + kl_coef * kl, critic, entropy, kl


def update(model: PolicyValue, optimizer: torch.optim.Optimizer, cfg: Config,
           batch: tuple[Tensor, ...], teacher: PolicyValue | None = None,
           step: int = 1) -> dict[str, float]:
    x, mask, action, logp, advantage, returns = batch
    advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-8)
    fields = (x, mask, action, logp, advantage, returns)
    coef = cfg.kl_weight(step)
    reference = None
    if coef:
        if teacher is None:
            raise ValueError("Missing frozen BC model")
        # All PPO epochs use the same observations and frozen logits.
        with torch.no_grad():
            reference = torch.cat([teacher(a, m)[0] for a, m in
                                   zip(x.split(cfg.batch_size), mask.split(cfg.batch_size))])
    totals = torch.zeros(4, device=x.device)
    model.train()
    for _ in range(cfg.epochs):
        for idx in torch.randperm(len(x), device=x.device).split(cfg.batch_size):
            optimizer.zero_grad(set_to_none=True)
            stats = loss(model, cfg, *(field[idx] for field in fields),
                         reference=reference[idx] if reference is not None else None,
                         kl_coef=coef)
            stats[0].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()
            totals[:len(stats)] += torch.stack(stats).detach() * len(idx)
    metrics = (totals / (len(x) * cfg.epochs)).tolist()
    return dict(zip(("loss", "value_loss", "entropy", "bc_kl"), metrics), bc_kl_coef=coef)
