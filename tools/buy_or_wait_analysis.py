"""One fit and one held-out comparison on complete source games."""
import json
from pathlib import Path

from tools.buy_or_wait import BASE, DEALS, OUT, SOURCES, freeze, save
import numpy as np


def fit(rows: list[dict]) -> dict:
    names = list(rows[0]["x"])
    x = np.array([[r["x"][k] for k in names] for r in rows], dtype=float)
    y = np.array([np.mean(differences(r)) for r in rows])
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    z = (x - x.mean(axis=0)) / scale
    ridge = z.T @ z + len(rows) * .1 * np.eye(len(names))
    slopes = np.linalg.solve(ridge, z.T @ (y - y.mean())) / scale
    return dict(intercept=float(y.mean() - x.mean(axis=0) @ slopes),
                weights=dict(zip(names, slopes.tolist())))


def choose(model: dict, x: dict[str, int]) -> bool:
    margin = model["intercept"] + sum(x[k] * w for k, w in model["weights"].items())
    return margin > 0 if margin else bool(x["buy"])


def differences(row: dict) -> list[int]:
    return [int(b == row["seat"]) - int(w == row["seat"]) for b, w in row["winners"]]


def metrics(row: dict, model: dict) -> dict[str, float]:
    x, seat = row["x"], row["seat"]
    buy = x["buy"]
    switch = choose(model, x) != buy
    opposite = np.array(differences(row)) * (1 - 2 * buy)
    cost = float(opposite.mean())
    hard = sum(pair[1 - buy] == seat for pair in row["winners"]) / DEALS
    gain = cost * switch
    return dict(n=1, hard=hard, rule=hard + gain, gain=gain, change=int(switch),
                wrong=int(cost > 0), tied=int(cost == 0), right=int(cost < 0),
                opposite=cost, hindsight=max(cost, 0), flagged=int(opposite[:2].sum() > 0),
                repeat=float(opposite[2:].mean()) * (opposite[:2].sum() > 0),
                buy=buy, buy_win=hard + (1 - buy) * cost, wait_win=hard + buy * cost,
                plus=float((opposite > 0).mean()) * switch,
                minus=float((opposite < 0).mean()) * switch)


def groups(x: dict[str, int]) -> list[str]:
    side = "buy" if x["buy"] else "wait"
    return ["all", side, side + (" early" if x["points"] <= 5 else " late"),
            side + (" near city" if x["city"] <= 1 else " far city"),
            side + (" army" if x["army"] else " no army")]


def resamples(size: int) -> np.ndarray:
    """Source multiplicities shared by all columns and subgroups."""
    rng = np.random.default_rng(BASE + 300_000)
    return np.stack([np.bincount(rng.integers(size, size=size), minlength=size)
                     for _ in range(10_000)]).astype(float)


def summarize(games: list[dict], model: dict) -> dict:
    weights = resamples(len(games))
    totals = {}
    for i, g in enumerate(games):
        for row in g["decisions"]:
            m = metrics(row, model)
            for name in groups(row["x"]):
                if name not in totals:
                    totals[name] = np.zeros((len(games), len(m)))
                totals[name][i] += list(m.values())
    if not totals:
        raise ValueError("No held-out decisions")
    result = {}
    for name, by_game in totals.items():
        counts = by_game.sum(axis=0)
        boot = weights @ by_game
        cols = dict(zip(m, range(len(m))))
        summary = dict(n=int(counts[0]))
        for key, j in cols.items():
            if key == "n":
                continue
            denom = cols["flagged"] if key == "repeat" else 0
            if not counts[denom]:
                continue
            ok = boot[:, denom] > 0
            values = 100 * boot[ok, j] / boot[ok, denom]
            summary[key] = [float(100 * counts[j] / counts[denom]),
                            *np.percentile(values, [2.5, 97.5]).tolist()]
        result[name] = summary
    eligible = np.array([g["eligible"] for g in games])
    result["eligible"] = [float(eligible.mean()),
                          *np.percentile(weights @ eligible / len(games), [2.5, 97.5]).tolist()]
    estimate, low, _ = result["all"]["gain"]
    result["passed"] = estimate >= 1.5 and low > 0
    return result


def read(i: int, lock: str) -> dict:
    game = json.loads((OUT / "games" / f"{BASE + i}.json").read_bytes())
    if (game["seed"] != BASE + i or game["lock"] != lock
            or len(game["decisions"]) != min(2, game["eligible"])):
        raise ValueError(f"Bad source {i}")
    for k, row in enumerate(game["decisions"]):
        if (row["first"] != BASE + 100_000 + 16 * i + 2 * DEALS * k
                or len(row["winners"]) != DEALS or row["seat"] not in range(4)
                or any(len(pair) != 2 or any(w is not None and w not in range(4) for w in pair)
                       for pair in row["winners"])):
            raise ValueError(f"Bad decision {i}/{k}")
    return game


def main() -> None:
    dest = OUT / "summary.json"
    if not dest.exists():
        run = json.loads((OUT / "complete.json").read_bytes())
        script = Path(__file__).resolve()
        lock = freeze(OUT, [script.with_name("buy_or_wait.py"), script.with_name("next69.py")],
                      dict(base=BASE, sources=SOURCES, deals=DEALS))
        if lock != run["lock"] or run["sources"] % 2:
            raise ValueError("Invalid source manifest")
        n = run["sources"]
        train = [r for i in range(0, n, 2) for r in read(i, lock)["decisions"]]
        model = fit(train)
        save(OUT / "fit.json", dict(lock=lock, n=len(train), model=model))
        test = [read(i, lock) for i in range(1, n, 2)]
        save(dest, dict(lock=lock, sources=n, train=len(train), **summarize(test, model)))
    print(dest.read_text())


if __name__ == "__main__":
    main()
