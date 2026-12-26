"""Measure camera and microphone on a real game that people followed and corrected.

    python -m catan.table.measure                     the newest table with saved photos or recordings
    python -m catan.table.measure runs/table/ID.json  that table
    python -m catan.table.measure runs/table/ID.json --photos my_folder

While a table is followed with saving on, its photos and recordings land in ``runs/table/media/ID``. The corrected log is
the truth. ``--photos`` compares other photos with the table as it stands at the end. Nothing leaves the computer.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import wave

import numpy as np

from .events import Event
from .session import merge
from .tracker import Tracker

EARLY, LATE = 20., 40.  # Seconds. People enter things a little before or after they happen.


def states(tracker: Tracker, at: float | None) -> list[Tracker]:
    """The table shortly before and after a moment, or as it ended."""
    if at is None:
        return [tracker]
    out = []
    for until in (at - LATE, at + EARLY):
        past = Tracker(tracker.start)
        for event in tracker.log:
            if event.time > until:
                break
            past.add(event, force=True)
        out.append(past)
    return out


def photo(path: Path, tracker: Tracker, at: float | None) -> Counter:
    import cv2

    from .vision.geometry import HARBORS
    from .vision.read import COLORS, island, look, pieces
    from catan.engine.board import COAST

    c: Counter = Counter()

    def add(name: str, right, keep=True) -> None:
        right, keep = np.broadcast_arrays(np.asarray(right, bool), np.asarray(keep, bool))
        c[name, "right"] += int((right & keep).sum())
        c[name, "all"] += int(keep.sum())

    image = cv2.imread(str(path))
    if image is None:
        print("cannot open", path.name)
        return c
    reading, board = look(image), tracker.board
    add("island found", reading is not None)
    if reading is None:
        return c
    reading = reading.facing(board.resources, board.numbers)
    guess = island(reading)
    add("terrain", np.array(guess.resources) == board.resources, reading.see_tiles > .5)
    add("number", np.array(guess.numbers) == board.numbers, reading.see_tiles > .5)
    harbors = np.full(len(HARBORS), -1)
    for edge, port in zip(board.harbor_edges, board.harbors):
        harbors[COAST.index(edge)] = port
    add("harbour", np.array(guess.harbors) == harbors)
    seats = tracker.start.colors or list(COLORS[:len(tracker.names)])
    got = pieces(reading, seats)
    now = [t.state for t in states(tracker, at)]

    def same(name: str, values: list[int]) -> np.ndarray:
        return np.any([np.array(getattr(s, name)) == values for s in now], axis=0)

    towns = same("buildings", got["buildings"]) & same("owners", got["owners"])
    built, paved = np.array(now[-1].buildings) > 0, np.array(now[-1].roads) >= 0
    seen, clear = reading.see_vertices > .5, reading.see_edges > .5
    add("settlement or city", towns, built & seen)
    add("empty corner", towns, ~built & seen)
    add("road", same("roads", got["roads"]), paved & clear)
    add("empty edge", same("roads", got["roads"]), ~paved & clear)
    add("robber", any(guess.robber == s.robber for s in now))
    return c


def near(tracker: Tracker, event: Event, at: float) -> bool:
    return any(-EARLY < e.time - at < LATE and merge(e, event) is not None for e in tracker.log)


def sound(path: Path, tracker: Tracker, at: float, ear) -> tuple[Counter, str]:
    from . import talk

    with wave.open(str(path)) as f:
        samples = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768
    heard = ear.hear(samples, tracker.names)
    found = talk.events(heard.text, states(tracker, at)[0], confidence=heard.confidence) if heard else []
    c: Counter = Counter()
    for event in found:
        c["heard moves that happened", "all"] += 1
        c["heard moves that happened", "right"] += near(tracker, event, at)
    return c, heard.text if heard else ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("table", type=Path, nargs="?")
    parser.add_argument("--photos", type=Path, help="a folder of photos of the table as it ended")
    args = parser.parse_args()
    path = args.table
    if path is None:
        kept = sorted(Path("runs/table/media").glob("*"), key=lambda p: p.stat().st_mtime)
        if not kept:
            raise SystemExit("No table has saved photos or recordings yet. Name a table and a folder of photos instead.")
        path = Path("runs/table") / f"{kept[-1].name}.json"
    tracker = Tracker.load(json.loads(path.read_text(encoding="utf-8")))
    media = path.parent / "media" / path.stem
    total: Counter = Counter()
    jobs: list[tuple[Path, float | None]] = [(p, int(p.stem.split("-")[0]) / 1000) for p in sorted(media.glob("*-photo.jpg"))]
    if args.photos:
        jobs += [(p, None) for p in sorted(args.photos.iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
    for file, at in jobs:
        total.update(photo(file, tracker, at))
    talks = sorted(media.glob("*-talk.wav"))
    if talks:
        from .speech import load
        ear = load()
        for file in talks:
            counts, text = sound(file, tracker, int(file.stem.split("-")[0]) / 1000, ear)
            total.update(counts)
            print(f"  {file.name}: {text or '(nothing understood)'}")
        ear.close()
    print(f"{len(jobs)} photos, {len(talks)} recordings")
    for name in dict.fromkeys(k for k, _ in total):
        right, n = total[name, "right"], total[name, "all"]
        print(f"{name:28} {right:6}/{n:<6} {right / max(1, n):7.2%}")


if __name__ == "__main__":
    main()
