"""One pinned timer or one fixed screen stage. Never runs a release gate."""
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

from offer_data import OUT, START, base, interval, np, save_json
from catan.rl import release_gate as gate, v8_play
from catan.rl.league import Player

SOURCE = base.CHAMPION.with_name("best.pt")


def inputs() -> dict:
    return gate._inputs(SOURCE, SOURCE, None, offers2=True)


def prepare() -> tuple[Player, Player]:
    return (gate._prepare(SOURCE, OUT / "candidate.pt", offers2=True),
            gate._prepare(SOURCE, OUT / "control.pt"))


def timing(offset: int) -> None:
    """Use the gate's exact timer. At game boundaries retain list lengths for cluster intervals."""
    path = OUT / f"time-{offset}.json"
    if path.exists():
        raise SystemExit("Already measured")
    hashes = inputs()
    candidate, _ = prepare()
    starts, arrays = [], []
    new_game = v8_play.Game.new

    def new(*args, **kwargs):
        # v8_play.timing's append-only call lists, read outside all timed regions.
        calls = sys._getframe(1).f_locals["calls"]
        starts.append([len(v) for v in calls.values()])
        if not arrays:
            arrays.extend(calls.values())
        return new_game(*args, **kwargs)

    with patch.object(v8_play.Game, "new", new):
        result = gate._timing(candidate, None, START + offset, 20)
    draws = np.random.default_rng(START + 300000).integers(20, size=(4000, 20))
    for j, key in enumerate(("trade", "build")):
        groups = np.split(arrays[j], np.array(starts)[1:, j])
        boot = np.array([np.percentile(np.concatenate([groups[i] for i in d]), 95) for d in draws])
        result[key]["interval"] = interval(result[key]["p95"], boot)[1:]
        result[key]["by_game"] = [len(g) for g in groups]
    assert hashes == inputs()
    result["passed"] = all(result[k]["p95"] <= 42 for k in ("trade", "build"))
    result["hashes"] = hashes
    save_json(result, path)
    print(result)


def screen(stage: str, offset: int) -> None:
    head = stage == "head"
    timer = json.loads((OUT / f"time-{offset}.json").read_bytes())
    hashes = inputs()
    if not timer["passed"] or hashes != timer["hashes"]:
        raise ValueError("Need passing timing on this candidate")
    field = range(START + (100000 if head else 200000), START + (100300 if head else 200300))
    rule = dict(hashes=hashes, timing=offset, head=[100000, 300, 330], paired=[200000, 300, 12])
    lock = OUT / "rule.json"
    if lock.exists() and json.loads(lock.read_bytes()) != rule:
        raise ValueError("Changed screen")
    if not lock.exists():
        save_json(rule, lock)
    digest = sha256(lock.read_bytes()).hexdigest()
    if not head:
        first = json.loads((OUT / "head.json").read_bytes())
        if not first["passed"] or first["lock"] != digest:
            raise ValueError("Head screen did not pass")
    result = OUT / f"{stage}.json"
    if result.exists():
        raise SystemExit("Screen complete")
    folder = OUT / stage
    folder.mkdir(exist_ok=True)
    paths = {s: folder / f"{s}.json" for s in field}
    players = prepare()
    with ProcessPoolExecutor(6) as pool:
        jobs = [pool.submit(gate._board, players, seed, head, path, digest)
                for seed, path in paths.items() if not path.exists()]
        for i, job in enumerate(as_completed(jobs), len(field) - len(jobs) + 1):
            job.result()
            if i % 10 == 0:
                print(stage, i, "boards saved", flush=True)
    if inputs() != hashes:
        raise ValueError("Candidate changed")
    rows = []
    for seed, path in paths.items():
        row = json.loads(path.read_bytes())
        if (row["rule_sha256"] != digest or row["seed"] != seed or len(row["winners"]) != (1 if head else 2)
                or any(len(g) != 4 or any(w not in (None, 0, 1, 2, 3) for w in g) for g in row["winners"])):
            raise ValueError(f"Invalid board {seed}")
        rows.append([sum(w == p for p, w in enumerate(game)) for game in row["winners"]])
    counts = np.array(rows)
    draws = np.random.default_rng(START + 300000).integers(300, size=(10000, 300))
    wins, samples = counts.sum(0), counts[draws].sum(1)
    report = dict(lock=digest, wins=wins.tolist(),
                  rates=[interval(w / 1200, s / 1200) for w, s in zip(wins, samples.T)])
    if head:
        report["passed"] = bool(wins[0] >= 330)
    else:
        report["difference"] = interval(wins[0] - wins[1], samples[:, 0] - samples[:, 1])
        report["passed"] = bool(wins[0] - wins[1] >= -12)
    save_json(report, result)
    print(report)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    if sys.argv[1] == "time":
        timing(int(sys.argv[2]))
    elif sys.argv[1] in ("head", "paired"):
        screen(sys.argv[1], int(sys.argv[2]))
