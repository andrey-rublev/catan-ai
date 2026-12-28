"""Read only completed task 71 runs. Pilot output is deliberately blinded."""
import argparse
from collections import Counter
from pathlib import Path

from tools.regret_map import DEALS, FULL, PILOT, SLOTS, digest, fingerprint, quotas, read, save
from catan.engine import actions as A

import numpy as np

METRICS = ("frequency", "selected_pct", "both_pct", "repeat_pct", "per100_decisions", "per100_games")
DRAWS = 20_000


def validate(game: dict, base: int, i: int, lock: str) -> None:
    counts = game["counts"]
    if (game["seed"] != base + i or game["lock"] != lock or counts.keys() != SLOTS.keys()
            or any(len(ns) != 4 or any(type(n) is not int or n < 0 for n in ns)
                   for ns in counts.values())):
        raise ValueError(f"Invalid source {i}")
    seen = set()
    taken = Counter()
    for k, row in enumerate(game["decisions"]):
        kind, seat = row["kind"], row["seat"]
        taken[kind, seat] += 1
        key = kind, row["index"]
        moves = row["usual"], row["other"]
        if (key in seen or row["index"] < 0 or row["turn"] < 0
                or seat not in range(4) or taken[kind, seat] > counts[kind][seat]
                or row["first"] != base + 2_000_000 + 256 * i + 4 * DEALS * k
                or moves[0] == moves[1] or A.BUY_DEV in moves
                or any(m not in range(A.TRADE_ACTION_SPACE_SIZE) for m in moves)
                or len(row["winners"]) != DEALS
                or any(len(pair) != 2 or any(p is not None and
                       (type(p) is not int or not 0 <= p < 4) for p in pair)
                       for pair in row["winners"])):
            raise ValueError(f"Invalid sample {i}/{k}")
        seen.add(key)
    for kind, limit in quotas(i).items():
        if sum(taken[kind, s] for s in range(4)) != min(limit, sum(counts[kind])):
            raise ValueError(f"Wrong {kind} sample size in source {i}")


def load(out: Path, pilot: bool) -> tuple[dict, list[dict]]:
    if not (out / "complete.json").is_file():
        raise RuntimeError("Unfinished collection")
    rule = read(out / "rule.json")
    base = PILOT if pilot else FULL
    if rule["pilot"] != pilot or rule["base"] != base:
        raise RuntimeError("Wrong run type. Pilot data cannot be used for inference")
    total = 5 * rule["cycles"]
    lock = digest(rule)
    if (total <= 0 or rule["deals"] != DEALS or rule["slots"] != SLOTS
            or rule["environment"] != fingerprint(pilot)
            or read(out / "complete.json") != dict(lock=lock, blocks=total)):
        raise RuntimeError("Inputs or completion record changed")
    blocks = out / "blocks"
    if {p.name for p in blocks.glob("*.json")} != {f"{i:06}.json" for i in range(total)}:
        raise RuntimeError("Incomplete or unexpected set of blocks")
    games = []
    for i in range(total):
        game = read(blocks / f"{i:06}.json")
        validate(game, base, i, lock)
        games.append(game)
    return rule, games


def differences(row: dict) -> list[int]:
    p = row["seat"]
    return [int(b == p) - int(a == p) for a, b in row["winners"]]


def score(d: list[int]) -> tuple[float, float, float]:
    """Half selection, strict replication, and reciprocal held-out gain."""
    a, b = sum(d[:2]) / 2, sum(d[2:]) / 2
    return ((int(a > 0) + int(b > 0)) / 2, float(a > 0 and b > 0),
            ((b if a > 0 else 0.) + (a if b > 0 else 0.)) / 2)


def totals(game: dict) -> np.ndarray:
    out = np.zeros((len(SLOTS), 6))
    for j, kind in enumerate(SLOTS):
        n = sum(game["counts"][kind])
        sample = [score(differences(row)) for row in game["decisions"] if row["kind"] == kind]
        out[j, :2] = n, len(sample)
        if sample:
            out[j, 2] = n
            out[j, 3:] = n * np.mean(sample, axis=0)
    return out


def metrics(sums: np.ndarray, n: int) -> np.ndarray:
    eligible, _, weight, selected, both, gain = np.moveaxis(sums, -1, 0)
    freq = eligible / (4 * n)
    with np.errstate(divide="ignore", invalid="ignore"):
        per = 100 * gain / weight
        return np.stack([freq, 100 * selected / weight, 100 * both / weight,
                         100 * both / selected, per, freq * per], axis=-1)


def resample(data: np.ndarray, seed: int, draws: int) -> np.ndarray:
    """Sample entire sources within slots. Use multiplicities to bound memory."""
    n = len(data)
    if n % 5 or not n:
        raise ValueError("Expected complete five-game cycles")
    rng = np.random.default_rng(seed)
    estimates = []
    chunk = max(1, min(256, 1_000_000 // n))
    for start in range(0, draws, chunk):
        size = min(chunk, draws - start)
        ids = rng.integers(n // 5, size=(size, n // 5, 5)) * 5 + np.arange(5)
        counts = np.stack([np.bincount(row.ravel(), minlength=n) for row in ids])
        sums = (counts @ data.reshape(n, -1)).reshape(size, *data.shape[1:])
        estimates.append(metrics(sums, n))
    return np.concatenate(estimates)


def worth_building(estimate: float, lower: float) -> bool:
    return lower > 0 and estimate >= 1.5


def summarize(games: list[dict], seed: int, draws: int = DRAWS) -> dict:
    data = np.stack([totals(g) for g in games])
    sums = data.sum(axis=0)
    points = metrics(sums, len(data))
    if not np.all(sums[:, 2]):
        raise ValueError("No sampled opportunities for at least one kind")
    samples = resample(data, seed, draws)
    tail = .025 / len(SLOTS)
    results = {}
    for j, kind in enumerate(SLOTS):
        row = dict(eligible=int(sums[j, 0]), decisions=int(sums[j, 1]),
                   pairs=DEALS * int(sums[j, 1]))
        for k, name in enumerate(METRICS):
            values = samples[:, j, k]
            valid = values[np.isfinite(values)]
            row[name] = ([float(points[j, k]), *np.quantile(valid, [tail, 1 - tail]).tolist()]
                         if len(valid) and np.isfinite(points[j, k]) else None)
        row["build"] = worth_building(*row["per100_games"][:2])
        results[kind] = row
    return dict(sources=len(data), draws=draws, tail=tail, rows=results)


def diagnostics(games: list[dict], seconds: float) -> dict:
    rows = [row for game in games for row in game["decisions"]]
    diffs = [differences(row) for row in rows]
    return dict(seconds=seconds, sources=len(games), decisions=dict(Counter(r["kind"] for r in rows)),
                pairs=len(rows) * DEALS, finishes=2 * len(rows) * DEALS,
                variance_raw=float(np.var(diffs, ddof=1)),
                variance_per_pair=DEALS * float(np.var([score(d)[2] for d in diffs], ddof=1)))


def table(summary: dict) -> str:
    def cell(values: list | None) -> str:
        return "n/a" if values is None else "{:.3f} [{:.3f}, {:.3f}]".format(*values)

    lines = ["| Kind | Eligible | Pairs | Per seat-game | Select % | Both % | Repeat % | "
             "Wins/100 decisions | Wins/100 games | Build |", "|" + "---|" * 10]
    for name, row in summary["rows"].items():
        columns = [name, str(row["eligible"]), str(row["pairs"]),
                   *(cell(row[k]) for k in METRICS), "yes" if row["build"] else "no"]
        lines.append("| " + " | ".join(columns) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    out = args.out
    rule, games = load(out, args.pilot)
    if args.pilot:
        report = diagnostics(games, read(out / "clock.json")["seconds"])
        save(out / "diagnostics.json", report)
        print(report)
    else:
        report = summarize(games, FULL + 300_000_000)
        save(out / "summary.json", dict(lock=digest(rule), **report))
        print(table(report))


if __name__ == "__main__":
    main()
