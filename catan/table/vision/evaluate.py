"""Measure the camera path on photos with known contents.

    python -m catan.table.vision.evaluate data/table/eval
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np

from .geometry import CORNERS, EDGES, HARBORS, TILES, VERTICES, project, turned
from .read import COLORS, NUMBERS, island, look, pieces


def score(path: Path) -> Counter:
    cv2.setNumThreads(1)
    c: Counter = Counter()

    def add(name: str, right, keep) -> None:
        right, keep = np.asarray(right, bool), np.asarray(keep, bool)
        c[name, "right"] += int((right & keep).sum())
        c[name, "all"] += int(keep.sum())

    with np.load(path) as data:
        y = dict(data)
    image = cv2.imread(str(path.with_suffix(".jpg")))
    reading = look(image)
    shown = y["dice"][y["dice"][:, 4] > 0] if len(y["dice"]) else y["dice"]
    size = np.linalg.norm(project(y["h"], CORNERS[:1]) - project(y["h"], CORNERS[3:4]))  # The island is this many pixels across.
    placed = False
    if reading is not None:
        # Turn the reading as the labels are.
        def off(r) -> float:
            return float(np.linalg.norm(project(r.homography, VERTICES) - project(y["h"], VERTICES), axis=1).mean() / size)
        reading = min((reading.turned(k) for k in range(6)), key=off)
        placed = off(reading) < .02
    add("board found", [placed], [True])
    c["false board", "all"] += 1
    c["false board", "right"] += reading is None or placed
    if not placed:
        return c
    st, sv, se, sh = (y[k].astype(bool) for k in ("see_tiles", "see_vertices", "see_edges", "see_harbors"))
    terrain = np.where(y["resources"] < 0, 5, y["resources"])
    number = np.array([NUMBERS.index(int(n)) for n in y["numbers"]])
    add("terrain", reading.terrain.argmax(1) == terrain, st)
    add("number", reading.number.argmax(1) == number, st)
    add("harbour", reading.harbor.argmax(1) == y["harbors"] + 1, sh)
    guess = island(reading)
    add("terrain, box known", np.array(guess.resources) == y["resources"], st)
    add("number, box known", np.array(guess.numbers) == y["numbers"], st)
    whole = guess.resources == y["resources"].tolist() and guess.numbers == y["numbers"].tolist()
    harbors = guess.harbors == y["harbors"].tolist()
    if st.all() and sh.all():
        add("whole island exact", [whole and harbors], [True])
        wrong = (np.array(guess.resources) != y["resources"]) | (np.array(guess.numbers) != y["numbers"])
        c["island errors flagged", "right"] += int(wrong[guess.doubt_tiles].sum())
        c["island errors flagged", "all"] += int(wrong.sum())
    if st[y["robber"]]:
        add("robber", [guess.robber == y["robber"]], [True])
    seats = sorted({*y["owners"][y["owners"] >= 0].tolist(), *y["roads"][y["roads"] >= 0].tolist()})
    if seats:
        got = pieces(reading, [COLORS[s] for s in seats])
        near = np.array([seats[o] if o >= 0 else -1 for o in got["owners"]])
        roads = np.array([seats[o] if o >= 0 else -1 for o in got["roads"]])
        built = y["buildings"] > 0
        add("building found", np.array(got["buildings"]) == y["buildings"], sv & built)
        add("building colour", near == y["owners"], sv & built & (np.array(got["buildings"]) > 0))
        add("empty corner", np.array(got["buildings"]) == 0, sv & ~built)
        add("road found", roads >= 0, se & (y["roads"] >= 0))
        add("road colour", roads == y["roads"], se & (y["roads"] >= 0) & (roads >= 0))
        add("empty edge", roads < 0, se & (y["roads"] < 0))
        add("all visible pieces exact", [((near == y["owners"]) & (np.array(got["buildings"]) == y["buildings"]) | ~sv).all()
                                         and ((roads == y["roads"]) | ~se).all()], [True])
    if len(shown) == 2:
        total = sum(d.value for d in reading.dice) if len(reading.dice) == 2 else 0
        add("dice total", [total == int(shown[:, 3].sum())], [True])
        sure = len(reading.dice) == 2 and min(d.confidence for d in reading.dice) > .8
        add("dice total when sure", [total == int(shown[:, 3].sum())], [sure])
    elif not len(y["dice"]):
        add("no dice seen in none", [len(reading.dice) < 2], [True])
    return c


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    files = sorted(args.folder.glob("*.npz"))[:args.limit]
    total: Counter = Counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for c in pool.map(score, files, chunksize=4):
            total.update(c)
    names = list(dict.fromkeys(k for k, _ in total))
    print(f"{len(files)} photos")
    for name in names:
        right, n = total[name, "right"], total[name, "all"]
        print(f"{name:28} {right:6}/{n:<6} {right / max(1, n):7.2%}")
    if args.json:
        args.json.write_text(json.dumps({k: [total[k, "right"], total[k, "all"]] for k in names}, indent=1))


if __name__ == "__main__":
    main()
