"""Train the networks on synthetic photos and export them for OpenCV. Run on a machine with a GPU.

    python -m catan.table.vision.train locator data/table/train --epochs 14
    python -m catan.table.vision.train reader data/table/train --epochs 16
    python -m catan.table.vision.train dice data/table/train --epochs 10
"""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from . import nets
from .geometry import CORNERS, EDGES, FLAT, HARBORS, SIZE, TILES, VERTICES, project, rotation, to_flat, turned

MODELS = Path(__file__).with_name("models")
NUMBER_INDEX = {n: i for i, n in enumerate(nets.NUMBERS)}


def letterbox(image: np.ndarray, side: int) -> tuple[np.ndarray, float]:
    scale = side / max(image.shape[:2])
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    out = np.zeros((side, side, 3), np.uint8)
    out[:small.shape[0], :small.shape[1]] = small[:side, :side]
    return out, scale


def unit_at(h: np.ndarray, pixel: np.ndarray) -> float:
    """Pixels per board unit around a pixel."""
    at = project(np.linalg.inv(h), pixel[None])[0]
    around = project(h, at + np.array([[0, 0], [.3, 0], [0, .3]]))
    return float(np.linalg.norm(around[1:] - around[0], axis=1).mean() / .3)


class Photos(Dataset):
    def __init__(self, folder: Path, task: str, training: bool = True, limit: int | None = None):
        self.files = sorted(folder.glob("*.npz"))[:limit]
        self.task, self.training = task, training

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        cv2.setNumThreads(1)
        path = self.files[i]
        image = cv2.imread(str(path.with_suffix(".jpg")))
        with np.load(path) as data:
            y = dict(data)
        rng = np.random.default_rng(None if self.training else i)
        return getattr(self, "_" + self.task)(image, y, rng)

    def _locator(self, image, y, rng):
        h = y["h"]
        if self.training:
            # Turn, zoom and shift the photo.
            height, width = image.shape[:2]
            m = cv2.getRotationMatrix2D((width / 2, height / 2), rng.uniform(-25, 25), rng.uniform(.65, 1.25))
            m[:, 2] += rng.uniform(-.1, .1, 2) * [width, height]
            image = cv2.warpAffine(image, m, (width, height), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT_101)
            warp = np.vstack([m, [0, 0, 1]])
            h = warp @ h
            if len(y["dice"]):
                y["dice"][:, :2] = project(warp, y["dice"][:, :2])
        small, scale = letterbox(image, nets.LOCATOR_SIZE)
        cells = nets.LOCATOR_SIZE // 4
        yy, xx = np.mgrid[:cells, :cells]
        maps = np.zeros((nets.HEATMAPS, cells, cells), np.float32)
        for k, (points, sigma) in enumerate(((project(h, CORNERS), 1.6), (project(h, TILES), 1.3), (project(h, VERTICES), 1.),
                                             (y["dice"][y["dice"][:, 4] > 0, :2], 1.))):
            for x, v in points * scale / 4 - .5:
                if -1 < x < cells and -1 < v < cells:
                    np.maximum(maps[k], np.exp(-((xx - x) ** 2 + (yy - v) ** 2) / (2 * sigma ** 2)), maps[k])
        return small.transpose(2, 0, 1), maps

    def _reader(self, image, y, rng):
        k = int(rng.integers(6)) if self.training else 0
        flat = FLAT.copy()
        if self.training:
            corners = np.array([[-5, -5], [5, -5], [5, 5], [-5, 5]], np.float32)
            noise = rng.normal(0, rng.uniform(0, .05), (4, 2)).astype(np.float32)
            flat = FLAT @ cv2.getPerspectiveTransform(corners, corners + noise)
        view = cv2.warpPerspective(image, flat @ rotation(k) @ np.linalg.inv(y["h"]), (SIZE, SIZE), flags=cv2.INTER_LINEAR)

        def turn(values, points):
            out = values.copy()
            out[turned(points, k)] = values
            return out

        numbers = np.array([NUMBER_INDEX[int(n)] for n in y["numbers"]])
        robber = (np.arange(19) == y["robber"]).astype(np.int64)
        target = dict(
            terrain=turn(np.where(y["resources"] < 0, 5, y["resources"]), TILES), number=turn(numbers, TILES),
            robber=turn(robber, TILES), see_tiles=turn(y["see_tiles"], TILES),
            building=turn(y["buildings"], VERTICES), owner=turn(y["owners"], VERTICES), see_vertices=turn(y["see_vertices"], VERTICES),
            road=turn(y["roads"], EDGES), see_edges=turn(y["see_edges"], EDGES),
            harbor=turn(y["harbors"] + 1, HARBORS), see_harbors=turn(y["see_harbors"], HARBORS))
        return view.transpose(2, 0, 1), {k: v.astype(np.int64) for k, v in target.items()}

    def _dice(self, image, y, rng):
        """Eight crops: the dice, and places that are none."""
        crops, values = [], []
        height, width = image.shape[:2]
        shown = [d for d in y["dice"] if d[4]]
        for i in range(8):
            if shown and i < 5:
                d = shown[int(rng.integers(len(shown)))]
                at, value = d[:2] + rng.normal(0, .035 if self.training else 0, 2) * unit_at(y["h"], d[:2]), int(d[3])
            else:
                around = project(y["h"], rng.uniform(-7, 7, (1, 2)))[0] if i < 7 else project(y["h"], TILES[rng.integers(19)][None])[0]
                at, value = around, 0
                if any(np.hypot(*(d[:2] - at)) < 1.2 * d[2] for d in y["dice"]):
                    value = -1
            crops.append(die_crop(image, y["h"], np.clip(at, 0, [width - 1, height - 1]),
                                  rng.uniform(0, 360) if self.training else 0, rng.uniform(.85, 1.2) if self.training else 1))
            values.append(value)
        return np.stack(crops).transpose(0, 3, 1, 2), np.array(values)


def die_crop(image: np.ndarray, h: np.ndarray, at: np.ndarray, angle: float = 0, zoom: float = 1) -> np.ndarray:
    half = .42 * unit_at(h, np.asarray(at, float))
    m = cv2.getRotationMatrix2D((float(at[0]), float(at[1])), angle, zoom * nets.DIE / 2 / half)
    m[:, 2] += nets.DIE / 2 - np.asarray(at)
    return cv2.warpAffine(image, m, (nets.DIE, nets.DIE), flags=cv2.INTER_AREA)


def paint(x: Tensor, training: bool) -> Tensor:
    """To [-1, 1], with extra light changes while training."""
    x = x.float() / 255
    if training:
        shape = (len(x), 1, 1, 1)
        gain = 1 + .25 * (torch.rand(shape, device=x.device) - .5)
        tint = 1 + .16 * (torch.rand((len(x), 3, 1, 1), device=x.device) - .5)
        gray = x.mean(1, keepdim=True)
        x = gray + (x - gray) * (.75 + .5 * torch.rand(shape, device=x.device))
        x = (x * gain * tint + .08 * (torch.rand(shape, device=x.device) - .5)).clamp(0, 1)
        x = (x + .02 * torch.rand(shape, device=x.device) * torch.randn_like(x)).clamp(0, 1)
    return x * 2 - 1


def pick(maps: Tensor, points: np.ndarray) -> Tensor:
    """Bilinear samples of dense maps at board points: batch, points, channels."""
    at = torch.as_tensor(to_flat(points) / SIZE * 2 - 1, dtype=maps.dtype, device=maps.device)
    grid = at[None, None].expand(len(maps), 1, -1, -1)
    return F.grid_sample(maps, grid, align_corners=False)[:, :, 0].transpose(1, 2)


def split(maps: Tensor) -> dict[str, Tensor]:
    return dict(zip(nets.HEADS, maps.split(list(nets.HEADS.values()), 1)))


def heat_loss(logits: Tensor, target: Tensor) -> Tensor:
    p = logits.sigmoid().clamp(1e-4, 1 - 1e-4)
    peak = (target > .92).float()
    loss = -(peak * (1 - p) ** 2 * p.log() + (1 - peak) * (1 - target) ** 4 * p ** 2 * (1 - p).log())
    return loss.sum() / peak.sum().clamp(min=1)


def reader_loss(maps: Tensor, y: dict[str, Tensor]) -> tuple[Tensor, dict[str, tuple[float, int]]]:
    m = split(maps.float())
    right: dict[str, tuple[float, int]] = {}
    total = maps.new_zeros(())

    def classes(name: str, points, target: Tensor, seen: Tensor, weight: float = 1., head: str | None = None) -> None:
        nonlocal total
        z = pick(m[head or name], points)
        keep = seen.bool() & (target >= 0)
        if keep.any():
            total = total + weight * F.cross_entropy(z[keep], target[keep], label_smoothing=.02)
            right[name] = float((z[keep].argmax(1) == target[keep]).sum()), int(keep.sum())

    def binary(name: str, points, target: Tensor, seen: Tensor, weight: float = 1.) -> None:
        nonlocal total
        z = pick(m[name], points)[..., 0]
        keep = seen.bool()
        total = total + weight * F.binary_cross_entropy_with_logits(z[keep], target[keep].float())
        ok, n = float(((z[keep] > 0) == target[keep].bool()).sum()), int(keep.sum())
        before = right.get(name, (0., 0))
        right[name] = before[0] + ok, before[1] + n

    classes("terrain", TILES, y["terrain"], y["see_tiles"])
    classes("number", TILES, y["number"], y["see_tiles"], 1.5)
    binary("robber", TILES, y["robber"], y["see_tiles"], 2.)
    classes("building", VERTICES, y["building"], y["see_vertices"], 2.)
    classes("color", VERTICES, y["owner"], y["see_vertices"])
    classes("road color", EDGES, y["road"], y["see_edges"], head="color")
    binary("road", EDGES, y["road"] >= 0, y["see_edges"], 2.)
    classes("harbor", HARBORS, y["harbor"], y["see_harbors"])
    for points, key in ((TILES, "see_tiles"), (VERTICES, "see_vertices"), (EDGES, "see_edges")):
        binary("seen", points, y[key], torch.ones_like(y[key]), .3)
    return total, right


def export(net: nn.Module, task: str, folder: Path = MODELS) -> Path:
    folder.mkdir(exist_ok=True)
    side = dict(locator=nets.LOCATOR_SIZE, reader=SIZE, dice=nets.DIE)[task]
    path = folder / f"{task}.onnx"
    torch.onnx.export(net.eval().cpu(), torch.zeros(1, 3, side, side), str(path), opset_version=13, input_names=["photo"],
                      output_names=["maps"], dynamo=False)
    return path


def train(task: str, folder: Path, epochs: int, batch: int, workers: int, lr: float, resume: Path | None,
          limit: int | None = None) -> None:
    torch.backends.cudnn.benchmark = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = getattr(nets, task)().to(device, memory_format=torch.channels_last)
    if resume:
        net.load_state_dict(torch.load(resume, map_location=device, weights_only=True))
    files = Photos(folder, task, limit=limit)
    loader = DataLoader(files, batch, shuffle=True, num_workers=workers, drop_last=True, persistent_workers=True, pin_memory=True)
    optimizer = torch.optim.AdamW(net.parameters(), lr, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=epochs * len(loader), pct_start=.15)
    scaler = torch.amp.GradScaler(device)
    out = Path("runs/table")
    out.mkdir(parents=True, exist_ok=True)
    print(task, sum(p.numel() for p in net.parameters()), "weights", len(files), "photos", flush=True)
    for epoch in range(epochs):
        net.train()
        start, losses, right = perf_counter(), [], {}
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = {k: v.to(device, non_blocking=True) for k, v in y.items()} if isinstance(y, dict) else y.to(device)
            if task == "dice":
                x, y = x.flatten(0, 1), y.flatten()
            x = paint(x, True).to(memory_format=torch.channels_last)
            with torch.autocast(device, torch.float16, enabled=device == "cuda"):
                z = net(x)
            if task == "locator":
                loss = heat_loss(z.float(), y)
            elif task == "reader":
                loss, stats = reader_loss(z, y)
                for k, (a, b) in stats.items():
                    old = right.get(k, (0, 0))
                    right[k] = old[0] + a, old[1] + b
            else:
                keep = y >= 0
                loss = F.cross_entropy(z.float()[keep], y[keep], label_smoothing=.02)
                old = right.get("dice", (0, 0))
                right["dice"] = old[0] + float((z[keep].argmax(1) == y[keep]).sum()), old[1] + int(keep.sum())
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(net.parameters(), 5.)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            losses.append(loss.detach())
        stats = " ".join(f"{k}={a / max(1, b):.4f}" for k, (a, b) in right.items())
        print(f"epoch {epoch + 1}/{epochs} loss={torch.stack(losses).mean():.4f} {stats} {perf_counter() - start:.0f}s", flush=True)
        torch.save(net.state_dict(), out / f"{task}.pt")
    print("exported", export(net, task), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=("locator", "reader", "dice"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--limit", type=int, help="use only the first photos")
    args = parser.parse_args()
    train(args.task, args.folder, args.epochs, args.batch, args.workers, args.lr, args.resume, args.limit)


if __name__ == "__main__":
    main()
