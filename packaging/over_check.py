"""Show a drawn game on this computer's real screen, put the coach over it, and photograph the result.

It checks that the coach reads the screen, marks the best move, and stays out of its own pictures. GitHub runs it before a
release (see .github/workflows/setup.yml), since its computers have a screen that nobody else uses.

    python packaging/over_check.py FOLDER
"""
import ctypes
from ctypes import wintypes
from pathlib import Path
import struct
import sys
from time import monotonic
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from catan.overlay import coach, guide, windows as system  # noqa: E402
from catan.table.screen_coach import see  # noqa: E402
from tests.overlay.test_overlay import buttons  # noqa: E402
from tests.screen.test_coach import play, screen  # noqa: E402

WIDTH, HEIGHT = 1920, 1080


def save(path: Path, image: np.ndarray) -> None:
    """A PNG file."""
    rows = b"".join(b"\0" + row.tobytes() for row in np.ascontiguousarray(image))

    def part(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", image.shape[1], image.shape[0], 8, 2, 0, 0, 0))
                     + part(b"IDAT", zlib.compress(rows, 6)) + part(b"IEND", b""))


def enlarge() -> None:
    """GitHub's screens start small."""
    mode = (ctypes.c_ubyte * 220)()  # DEVMODEW
    struct.pack_into("<H", mode, 68, 220)
    struct.pack_into("<I", mode, 72, 0x80000 | 0x100000)  # Width and height are given.
    struct.pack_into("<II", mode, 172, WIDTH, HEIGHT)
    print("Screen size change:", ctypes.windll.user32.ChangeDisplaySettingsW(mode, 0))


def wait(seconds: float, done=lambda: False) -> bool:
    end = monotonic() + seconds
    while monotonic() < end:
        system.pump()
        if done():
            return True
        ctypes.windll.kernel32.Sleep(20)
    return False


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    system.sharp()
    if system.monitor()[2:] != (WIDTH, HEIGHT):
        enlarge()
    x, y, width, height = system.monitor()
    print("Screen:", width, height)
    state = play(22, 44)
    picture, _ = screen(state, me=state.current_player)
    picture, _ = buttons(picture, see(picture).layout)
    game = np.full((height, width, 4), 255, np.uint8)
    game[..., :3] = guide.SEA[::-1]
    h, w = min(height, picture.shape[0]), min(width, picture.shape[1])
    game[:h, width - w:, :3] = picture[:h, :w, ::-1]
    below = system.Layer("game", captured=True)
    below.show(game, x, y)
    wait(1)
    eye = system.Eye((x, y, width, height))
    before = eye.look()[..., 2::-1].copy()
    save(out / "game.png", before)
    over = coach.Overlay()
    over.start()
    try:
        good = wait(40, lambda: over._shown is not None and any(says == "move 0" for _, says in over._shown[1]))
        wait(1.5)
        assert over.error is None and over.running, over.error
        assert good, "The coach showed no move"
        hidden = eye.look()[..., 2::-1].copy()
        for window in list(system.Layer._made):
            ctypes.windll.user32.SetWindowDisplayAffinity(wintypes.HWND(window), 0)
        wait(.3)
        seen = eye.look()[..., 2::-1].copy()
        save(out / "coach.png", seen)
        own = (np.abs(hidden.astype(int) - before).sum(2) > 30).mean()
        gold = (np.abs(seen.astype(int) - guide.GOLD).sum(2) < 12).sum()
        marks = over._shown[3]
        print(f"In its own pictures: {own:.4%} of the screen. Gold pixels for the player: {gold}. Frames: {marks and marks[0].shape}")
        assert own < .0005, "The coach sees itself"
        assert marks and gold > 500, "Nothing is marked"
    finally:
        over.stop()
        below.close()
        eye.close()
    print("The coach over the game works.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
