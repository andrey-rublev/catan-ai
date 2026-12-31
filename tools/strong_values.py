"""Do values learned from games between four of the best Hards judge better, and win more? On the graphics card.

All values so far learned from games that the much weaker v7a-trader finished. Two better teachers in a row judged those
games better and only the first won more (docs/board_values.md). This learns from the games of tools/strong_games.py.
Fixed before the first full fit:
  * Split by seed: one game in 12 only chooses, one in 12 only judges, the rest train. A training game gives at most
    45 of its positions, at random: they share one result, and the card has to hold them all.
  * Two board networks of medium's shape: "tuned" starts from the best teacher so far (long, runs/board_teacher) and takes
    5 passes at 3e-4, "fresh" starts from nothing and takes 12 at 1e-3.
  * Teachers: tuned, fresh and both, each alone and averaged in log-odds with the values of today's Hard. The choosing
    games pick one.
  * Lessons: today's fast network learns that teacher's answers at 1e-3 for 20 and for 60 passes. The choosing games pick
    the pass and the lesson.
  * "fair" is today's values with the offset and slope that suit the choosing games best. Strong games end differently,
    so today's values may only be off by such a shift, and removing it chooses no better turns.
  * GOES ON only if the pupil leads today's values and "fair" on the judging games, both whole 95% intervals by game
    above zero, and "fair" by at least 0.6 thousandths. A lead of 0.87 won its match, one of 0.47 missed it.
  * Then one match: one seat with the new values against three of today's Hard, 10,000 fresh boards x 4 seats. It passes
    if the whole 95% interval, boards resampled, lies above 25%. The release gate and the laptop's timing still follow.

    .venv\\Scripts\\python.exe -u tools/strong_values.py fit
    .venv\\Scripts\\python.exe -u tools/strong_values.py match --workers 26
    .venv\\Scripts\\python.exe -u tools/strong_values.py fit --limit 600 --passes 1 --device cpu --out runs/strong_values_smoke
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

OUT, GAMES = ROOT / "runs/strong_values", ROOT / "runs/strong_games/games"
TODAY = ROOT / "runs/value_lesson/value.npz"
NETS = dict(tuned=dict(passes=5, seed=31, lr=3e-4), fresh=dict(passes=12, seed=32, lr=1e-3))
TEACHERS = {"tuned": (["tuned"], False), "fresh": (["fresh"], False), "both": (["tuned", "fresh"], False),
            "tuned+today": (["tuned"], True), "fresh+today": (["fresh"], True), "both+today": (["tuned", "fresh"], True)}
LESSONS = dict(short=20, full=60)  # passes
MOST, NEEDED = 45, .6
MATCH_FIRST, BOARDS = 2_902_000_000_000, 10_000


def split(paths: list[Path]) -> dict[str, list[Path]]:
    """Choosing: seeds that 12 divides. Judging: the seeds right after them."""
    parts = dict(train=[], held=[], check=[])
    for path in sorted(paths, key=lambda p: int(p.stem)):
        parts[{0: "held", 1: "check"}.get(int(path.stem) % 12, "train")].append(path)
    return parts


def fit(args: argparse.Namespace) -> dict:
    import numpy as np
    import torch

    import board_teacher as T
    import board_values as board
    import hard_values as hard
    from catan.rl.train import save_json

    torch.set_num_threads(2)
    paths = sorted(GAMES.glob("*.npz"), key=lambda p: int(p.stem))
    T.pack(args.out, split(paths[:args.limit] if args.limit else paths), MOST)
    # The choosing and judging games are only read in order, so they can wait in main memory. All three need 10 GB.
    train = T.unpack(args.out, "train", args.device)
    held, check = (T.unpack(args.out, name, args.device, "cpu") for name in ("held", "check"))
    print(len(train["won"]), "positions", len(held["won"]), "choosing", len(check["won"]), "judging", flush=True)
    won = torch.from_numpy(train["won"].astype(np.float32)).to(args.device)
    today = board.network(TODAY)
    models = dict(flat=T.Flat(today))
    for name, arm in NETS.items():
        torch.manual_seed(arm["seed"])
        model = board.BoardNet(**board.ARMS["medium"])
        if name == "tuned":
            model.load_state_dict(torch.load(T.OUT / "long.pt", weights_only=True, map_location="cpu")["best"])
        models[name] = T.fit(name, model, train["obs"], won, held, args.passes or arm["passes"], arm["seed"], args.out, "cycle", arm["lr"])
    for model in models.values():
        model.to(args.device).eval()
    parts = {k: {name: T.odds(model, d["obs"]) for name, model in models.items()} for k, d in (("held", held), ("check", check))}
    teachers = {k: {name: T.average(p, *how) for name, how in TEACHERS.items()} for k, p in parts.items()}
    chosen = min(TEACHERS, key=lambda n: T.error(teachers["held"][n], held))
    plain = T.chance(parts["check"]["flat"])
    shift = hard.calibration(T.chance(parts["held"]["flat"]), held["won"])
    fair = hard.calibrated(plain, shift)

    def leads(odds) -> dict:
        value = T.chance(odds)
        return dict(today=hard.lead(check, value, plain), fair=hard.lead(check, value, fair))

    result = dict(train=len(won), shift=shift.tolist(), fair=hard.lead(check, fair, plain), teacher=chosen,
                  choosing={n: 1000 * T.error(v, held) for n, v in teachers["held"].items()},
                  teachers={n: leads(v) for n, v in teachers["check"].items()}, goes_on=False)
    save_json(result, args.out / "teacher.json")
    print(json.dumps(result, indent=1), flush=True)

    names, flat = TEACHERS[chosen]
    path = args.out / "lessons.npy"
    if not path.exists():
        asked = {n: T.odds(models[n], train["obs"]) for n in {*names, *(["flat"] if flat else [])}}
        np.save(args.out / "lessons.part.npy", T.chance(T.average(asked, names, flat)).astype(np.float32))
        os.replace(args.out / "lessons.part.npy", path)
    target = torch.from_numpy(np.load(path)).to(args.device)
    pupils = {name: T.fit(f"lesson-{name}", T.Flat(today), train["obs"], target, held, args.passes or passes, 33, args.out, "cosine")
              for name, passes in LESSONS.items()}
    picked = min(pupils, key=lambda n: T.error(T.odds(pupils[n], held["obs"]), held))
    np.savez(args.out / "value.part.npz", **pupils[picked].net.cpu_weights())
    os.replace(args.out / "value.part.npz", args.out / "value.npz")
    result.update(lesson=picked, lessons={n: leads(T.odds(m, check["obs"])) for n, m in pupils.items()})
    lead = result["lessons"][picked]
    result["goes_on"] = bool(all(x["ci95"][0] > 0 for x in lead.values()) and lead["fair"]["gain"] >= NEEDED and not args.limit)
    save_json(result, args.out / "result.json")
    print(json.dumps(result, indent=1), flush=True)
    return result


def play(args: argparse.Namespace) -> dict:
    import lesson_match as M

    if M.native._LIB is None:
        raise SystemExit("Needs the compiled library")
    if not args.smoke and not json.loads((args.out / "result.json").read_text())["goes_on"]:
        raise SystemExit("The new values did not pass their check")
    path = args.out / "value.npz"
    [M.lesson(p) for p in (path, TODAY)]
    out = args.out / ("match_smoke" if args.smoke else "match")
    out.mkdir(parents=True, exist_ok=True)
    first, boards = (MATCH_FIRST + M.S.SMOKE, 4) if args.smoke else (MATCH_FIRST, BOARDS)
    return M.hard.step("result", M.match, first, boards, args.workers, out, path, TODAY, out=out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("fit", "match"))
    parser.add_argument("--limit", type=int, default=0, help="use only this many games. It never goes on")
    parser.add_argument("--passes", type=int, default=0, help="passes of every network, for a smoke test")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=26)
    parser.add_argument("--smoke", action="store_true", help="a match of 16 games")
    parser.add_argument("--out", type=lambda x: Path(x).resolve(), default=OUT)
    args = parser.parse_args()
    if args.passes and not args.limit:
        parser.error("--passes is for smoke tests with --limit")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.step == "match":
        return 0 if play(args)["passed"] or args.smoke else 3
    return 0 if fit(args)["goes_on"] or args.limit else 3


if __name__ == "__main__":
    sys.exit(main())
