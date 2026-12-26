"""Write synthetic photos with their labels to disk.

    python -m catan.table.vision.dataset data/table/train --count 16000 --workers 8
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import cv2
import numpy as np

from .geometry import EDGES, HARBORS, TILES, VERTICES, project
from .render import Photo, make

EVAL_SEED = 10_000_000  # Seeds from here on are for measuring only.


def labels(photo: Photo) -> dict[str, np.ndarray]:
    scene, h = photo.scene, photo.homography
    height, width = photo.covered.shape

    def seen(points: np.ndarray) -> np.ndarray:
        """In the picture and not under a hand."""
        out = np.zeros(len(points), np.uint8)
        for i, (x, y) in enumerate(project(h, points)):
            if 0 <= x < width and 0 <= y < height:
                out[i] = photo.covered[int(y), int(x)] < 128
        return out

    return dict(
        h=h, size=np.array([width, height]), resources=np.array(scene.resources, np.int8), numbers=np.array(scene.numbers, np.int8),
        harbors=np.array(scene.harbors, np.int8), owners=np.array(scene.owners, np.int8),
        buildings=np.array(scene.buildings, np.int8), roads=np.array(scene.roads, np.int8), robber=np.array(scene.robber),
        dice=np.array([(*d, not photo.covered[int(d[1]), int(d[0])]) for d in photo.dice], np.float32).reshape(-1, 5),
        see_tiles=seen(TILES), see_vertices=seen(VERTICES), see_edges=seen(EDGES), see_harbors=seen(HARBORS))


def write(folder: Path, seed: int, heldout: bool) -> None:
    path = folder / f"{seed:08}"
    if path.with_suffix(".npz").exists():
        return
    photo = make(seed, heldout)
    cv2.imwrite(str(path.with_suffix(".jpg")), photo.image, [cv2.IMWRITE_JPEG_QUALITY, 93])
    np.savez(path.with_suffix(".npz"), **labels(photo))


def _quiet() -> None:
    cv2.setNumThreads(1)
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), 0x4000)  # Below normal.


def generate(folder: Path, count: int, first: int, heldout: bool, workers: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers, initializer=_quiet) as pool:
        jobs = [pool.submit(write, folder, seed, heldout) for seed in range(first, first + count)]
        for i, job in enumerate(jobs, 1):
            job.result()
            if i % 1000 == 0:
                print(i, "scenes", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--heldout", action="store_true", help="fonts, hues and shapes that training never shows")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    generate(args.folder, args.count, args.first, args.heldout, args.workers)


if __name__ == "__main__":
    main()
