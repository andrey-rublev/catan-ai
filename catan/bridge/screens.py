"""Windows owns inference and connects to the selected Ubuntu display over local CDP."""
from __future__ import annotations

import shutil
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from typing import Iterator

ROOT = Path(__file__).resolve().parents[2]
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
UBUNTU = ["wsl.exe", "-d", "Ubuntu", "-e", "bash"]


def ports(n: int) -> tuple[int, int, int]:
    if type(n) is not int or not 1 <= n <= 3:
        raise ValueError("Choose screen 1, 2 or 3")
    return 5900 + n, 6080 + n, 9220 + n


def viewer(n: int) -> str:
    return f"http://localhost:{ports(n)[1]}/vnc.html?autoconnect=1&resize=scale"


def screen_command(n: int, stop: bool = False) -> list[str]:
    ports(n)
    return UBUNTU + ["scripts/wsl_screen.sh", "--screen", str(n)] + (["--stop"] if stop else [])


def detect() -> dict:
    result = dict(wsl=False, ubuntu=False, ready=False, error="")
    if not shutil.which("wsl.exe"):
        return result
    try:
        def run(args: list[str]) -> subprocess.CompletedProcess:
            return subprocess.run(args, cwd=ROOT, capture_output=True, timeout=45, creationflags=HIDDEN)

        listing = run(["wsl.exe", "--list", "--quiet"])
        result["wsl"] = listing.returncode == 0
        if not result["wsl"]:
            result["error"] = "Windows could not list WSL distributions."
            return result
        raw = listing.stdout
        encoding = "utf-16-le" if b"\x00" in raw else "utf8"
        names = raw.decode(encoding, errors="replace").lstrip("\ufeff").splitlines()
        result["ubuntu"] = any(s.strip().casefold() == "ubuntu" for s in names)
        if result["ubuntu"]:
            result["ready"] = run(UBUNTU + ["scripts/wsl_screen.sh", "--check"]).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        result["error"] = "WSL did not respond. Check Ubuntu in a terminal."
    return result


def setup(action: str) -> None:
    command = {"install": ["wsl.exe", "--install", "-d", "Ubuntu"],
               "setup": UBUNTU + ["scripts/wsl_setup.sh"]}[action]
    subprocess.Popen(["cmd.exe", "/d", "/k", *command], cwd=ROOT,
                     creationflags=subprocess.CREATE_NEW_CONSOLE)


def listening(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(.15)
        return sock.connect_ex(("127.0.0.1", port)) == 0


@contextmanager
def desktop(n: int, stop: Event) -> Iterator[str]:
    vnc, view, cdp = ports(n)
    if any(listening(p) for p in (vnc, view, cdp)):
        # Only clean an abandoned run with an unowned supervisor lock.
        subprocess.run(screen_command(n) + ["--clean"], cwd=ROOT, timeout=12, creationflags=HIDDEN)
        if any(listening(p) for p in (vnc, view, cdp)):
            raise RuntimeError("A screen port is in use. Stop the old desktop first.")
    process = subprocess.Popen(screen_command(n), cwd=ROOT, stdin=subprocess.PIPE,
                               creationflags=HIDDEN)
    try:
        deadline = time.monotonic() + 45
        while not stop.wait(.25) and time.monotonic() < deadline:
            if process.poll() is not None:
                break
            if listening(cdp) and listening(view) and listening(vnc):
                yield f"http://127.0.0.1:{cdp}"
                return
        raise RuntimeError("Screen failed to start. Refresh setup and inspect the Ubuntu screen log.")
    finally:
        try:
            process.communicate(input=b"stop\n", timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            subprocess.run(screen_command(n, True), cwd=ROOT, timeout=10, creationflags=HIDDEN)
