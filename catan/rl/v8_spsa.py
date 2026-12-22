"""Two-sided score updates in perturbation units, plus a noisy power experiment."""
from random import Random

import numpy as np

from .evaluate import wilson

# Ordered by expected relevance. Compare prefixes in the simulation.
NAMES = ("margin", "prior", "floor", "dev", "road", "income", "temperature", "allowance",
         "retry", "risk", "worlds", "limit", "partner", "draft_weight", "close_gap", "defense_vp")
BATCH = 504


def schedule(index: int, gain: float) -> tuple[float, float]:
    age = 1 + index / 100
    return gain / age**.602, age**-.101


def perturb(theta: np.ndarray, signs: np.ndarray, c: float) -> tuple[np.ndarray, np.ndarray]:
    # Project the center separately so both probes are always symmetric.
    return theta + signs * c, theta - signs * c


def update(theta: np.ndarray, signs: np.ndarray, score: np.ndarray | float,
           index: int, gain: float) -> np.ndarray:
    a, c = schedule(index, gain)
    return np.clip(theta + (a / c) * signs * (score - .5), -1., 1.)


def direction(n: int, index: int) -> np.ndarray:
    rng = Random(f"v8-spsa:{index}")
    return np.array([rng.choice((-1., 1.)) for _ in range(n)])


def simulate(n: int, gain: float, strength: float, iterations: int, trials: int = 512,
             *, constant: bool = False) -> dict:
    """Strongest six coordinates together have 1.5 pp of quadratic headroom at strength=1."""
    rng = np.random.default_rng(41)
    magnitude = np.array([.0035, .003, .0025, .002, .002, .002,
                          .0018, .0017, .0015, .0015, .0005, .0004, .0003, .0002, .0001, 0.])
    optimum = rng.choice([-1., 1.], size=(trials, n)) * np.sqrt(strength * magnitude[:n] / .002)
    theta = np.zeros_like(optimum)
    total = np.zeros_like(theta)

    def value(x: np.ndarray) -> np.ndarray:
        # Round count and VP settings just as in the policy.
        if n > 10:
            x = x.copy()
            x[:, 10:12] = np.rint(x[:, 10:12])
            if n == 16:
                x[:, 15] = np.rint(x[:, 15])
        return .002 * (optimum**2 - (x - optimum)**2).sum(axis=1, keepdims=True)

    for i in range(iterations):
        signs = rng.choice([-1., 1.], size=theta.shape)
        step = 0 if constant else i
        plus, minus = perturb(theta, signs, schedule(step, gain)[1])
        p = .5 + (4/3) * (value(plus) - value(minus))
        theta = update(theta, signs, rng.binomial(BATCH, p)/BATCH, step, gain)
        if i >= iterations // 2:
            total += theta
    delta = value(total / (iterations - iterations // 2))
    wins = rng.binomial(4800, .25 + delta)
    cutoff = next(w for w in range(1200, 4801) if wilson(w, 4800)[0] > .25)
    return dict(dim=n, gain=gain, strength=strength, iterations=iterations, trials=trials,
                constant=constant,
                pp=round(100*float(delta.mean()), 3), sd=round(100*float(delta.std()), 3),
                head_pass=round(float((wins >= cutoff).mean()), 3))


def main() -> None:
    from .v7 import save_json
    from .v8_probe import OUT

    OUT.mkdir(exist_ok=True)
    rows = [simulate(n, gain, strength, steps)
            for steps in (300, 600)
            for strength in (.25, .6, 1.)
            for n in (6, 10, 12, 16)
            for gain in (.5, 1., 2., 4.)]
    rows.extend(simulate(10, 2., strength, steps, constant=True)
                for steps in (300, 600) for strength in (.25, .6, 1.))
    for row in rows:
        print(*row.values())
    save_json(dict(simulation=rows), OUT / "simulation.json")


if __name__ == "__main__":
    main()
