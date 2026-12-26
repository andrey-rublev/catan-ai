"""The three small networks. Needs torch, for training and export only. Reading a photo needs OpenCV alone."""
import torch
from torch import Tensor, nn
from torch.nn import functional as F

LOCATOR_SIZE = 384
HEATMAPS = 4  # Corner tiles, tiles, corners, dice.
HEADS = dict(terrain=6, number=11, robber=1, building=3, color=8, road=1, harbor=7, seen=1)
NUMBERS = (0, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12)


def block(a: int, b: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class Residual(nn.Module):
    def __init__(self, n: int):
        super().__init__()
        self.body = nn.Sequential(block(n, n), nn.Conv2d(n, n, 3, 1, 1, bias=False), nn.BatchNorm2d(n))

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(x + self.body(x))


class Hourglass(nn.Module):
    """Down by two for each width, and back up to 1/``out``."""

    def __init__(self, widths: tuple[int, ...], outputs: int, out: int):
        super().__init__()
        self.stem = block(3, widths[0], 2)
        self.down = nn.ModuleList(nn.Sequential(block(a, b, 2), Residual(b)) for a, b in zip(widths, widths[1:]))
        self.steps = len(widths) - {4: 2, 8: 3}[out]
        self.side = nn.ModuleList(nn.Conv2d(widths[-1 - i], widths[-2 - i], 1) for i in range(self.steps))
        self.up = nn.ModuleList(Residual(widths[-2 - i]) for i in range(self.steps))
        last = widths[-1 - self.steps]
        self.head = nn.Sequential(block(last, 2 * last), nn.Conv2d(2 * last, outputs, 1))

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        skips = []
        for layer in self.down:
            x = layer(x)
            skips.append(x)
        for i, (side, up) in enumerate(zip(self.side, self.up)):
            x = up(F.interpolate(side(x), scale_factor=2, mode="nearest") + skips[-2 - i])
        return self.head(x)


def locator() -> nn.Module:
    net = Hourglass((16, 32, 64, 112, 160), HEATMAPS, 4)
    nn.init.constant_(net.head[-1].bias, -3.)
    return net


def reader() -> nn.Module:
    return Hourglass((24, 48, 96, 144, 192), sum(HEADS.values()), 8)


def dice() -> nn.Module:
    """One map for each value. A die is a peak in the map of the value it shows."""
    net = Hourglass((16, 32, 64, 96), 6, 4)
    nn.init.constant_(net.head[-1].bias, -3.)
    return net
