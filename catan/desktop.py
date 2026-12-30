"""Catan AI as a desktop app: a window of its own, with no terminal, tabs or address bar.

The page is served from this computer to itself alone, and Edge (or Chrome) shows it as an app.
Closing the window stops the server. Unfinished games are saved and can be continued.

    python -m catan.desktop               # open it
    python -m catan.desktop --shortcut    # put an icon on the desktop and in the Start menu
"""
import argparse
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from threading import Thread
from time import monotonic, sleep
import urllib.request

REPO = Path(__file__).resolve().parents[1]
ICON = Path(__file__).with_name("desktop.ico")


def data_folder() -> Path:
    """Where saves and settings go: this repository, or the player's profile for the installed app."""
    if not getattr(sys, "frozen", False):
        return REPO
    profile = Path(os.environ["LOCALAPPDATA"])
    old = profile / "Tidehold"  # The app's earlier name, and games someone may still want.
    return old if old.exists() else profile / "Catan AI"


DATA = data_folder()
HOME = DATA / "runs" / "desktop"
PROFILE = HOME / "window"  # The window's own browser profile: its size, settings and seats in unfinished games.
LOG = HOME / "app.log"
PORTS = 8000, 8123, 8124  # The browser keeps settings per port, so the port must not change from one start to the next.
MUTEX = "Tidehold-desktop"
WINDOW_SIZE = "1400,900"
START_S = 60.  # The most that the server or the first window may take.
GONE_S = 2.  # How long the app lasts without a window.


def find_app() -> str | None:
    """The address of an app that already runs on this computer."""
    for port in PORTS:
        url = f"http://127.0.0.1:{port}/"
        try:
            with socket.create_connection(("127.0.0.1", port), .3):
                pass
            with urllib.request.urlopen(url + "manifest.webmanifest", timeout=3) as answer:
                if json.loads(answer.read())["short_name"] == "Catan AI":
                    return url
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


def listen() -> socket.socket:
    """The first of our ports that no other program uses."""
    for port in PORTS:
        sock = socket.socket()
        try:
            if os.name == "nt":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.bind(("127.0.0.1", port))
            return sock
        except OSError:
            sock.close()
    raise RuntimeError(f"Other programs are using ports {', '.join(map(str, PORTS))}.")


def find_browser() -> str:
    for variable in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        for program in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"):
            if (folder := os.environ.get(variable)) and (path := Path(folder, program)).exists():
                return str(path)
    if found := shutil.which("msedge") or shutil.which("chrome"):
        return found
    raise RuntimeError("Catan AI needs Microsoft Edge or Google Chrome to show its window.")


def open_window(url: str) -> None:
    subprocess.Popen([find_browser(), f"--app={url}", f"--user-data-dir={PROFILE}", f"--window-size={WINDOW_SIZE}",
                      # Windows' own animation switch would hide every move. Settings in the app still turns them off.
                      "--force-prefers-no-reduced-motion", "--no-first-run", "--no-default-browser-check", "--disable-background-mode"],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def windows() -> list[int]:
    """The app's open windows, minimized ones too.

    A browser has one hidden window that is named after its profile folder. The process that owns it
    owns all the windows of that profile, whichever start of the app opened them.
    """
    user = ctypes.WinDLL("user32")
    user.FindWindowExW.argtypes = wintypes.HWND, wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR
    user.FindWindowExW.restype = wintypes.HWND
    user.GetWindowThreadProcessId.argtypes = wintypes.HWND, ctypes.POINTER(wintypes.DWORD)
    user.IsWindowVisible.argtypes = user.GetWindowTextLengthW.argtypes = wintypes.HWND,

    def owner(window: int) -> int:
        process = wintypes.DWORD()
        user.GetWindowThreadProcessId(window, ctypes.byref(process))
        return process.value

    messages_only = wintypes.HWND(-3)
    hidden = user.FindWindowExW(messages_only, None, "Chrome_MessageWindow", str(PROFILE))
    if not hidden:
        return []
    browser, found, window = owner(hidden), [], None
    while window := user.FindWindowExW(None, window, "Chrome_WidgetWin_1", None):
        # The browser's own small pop-ups have no title.
        if user.IsWindowVisible(window) and user.GetWindowTextLengthW(window) and owner(window) == browser:
            found.append(window)
    return found


def show(window: int) -> None:
    user = ctypes.WinDLL("user32")
    for call in (user.IsIconic, user.SetForegroundWindow):
        call.argtypes = wintypes.HWND,
    user.ShowWindow.argtypes = wintypes.HWND, ctypes.c_int
    if user.IsIconic(window):
        user.ShowWindow(window, 9)  # SW_RESTORE
    user.SetForegroundWindow(window)


def open_or_show(url: str) -> None:
    if already := windows():
        show(already[0])
    else:
        open_window(url)


def wait_until_closed(now=monotonic, pause=sleep) -> None:
    """Return when the window has been closed, or if none ever opens."""
    seen, last = False, now()
    while True:
        if windows():
            seen, last = True, now()
        elif now() - last > (GONE_S if seen else START_S):
            if not seen:
                raise RuntimeError("The browser did not open a window for Catan AI.")
            return
        pause(.5)


def first_start() -> bool:
    """False if the app is already open or is just starting. Windows forgets the name when the app ends."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.CreateMutexW(None, False, MUTEX)
    return ctypes.get_last_error() != 183  # ERROR_ALREADY_EXISTS


def run() -> None:
    first, url = first_start(), find_app()
    deadline = monotonic() + START_S
    while not first and not url and monotonic() < deadline:  # A second double-click while the first one starts.
        sleep(.3)
        url = find_app()
    if url:
        patience = monotonic() + 5
        while not first and not windows() and monotonic() < patience:  # Its window may be about to open.
            sleep(.2)
        open_or_show(url)
        return

    # Before NumPy loads: one bot move does not need all processor threads.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    import uvicorn

    from catan.server.app import create_app

    sock = listen()
    saves = Path(os.getenv("TIDEHOLD_SAVES") or "runs/saves")
    server = uvicorn.Server(uvicorn.Config(create_app(saves), log_level="warning", timeout_graceful_shutdown=3))
    thread = Thread(target=server.run, kwargs=dict(sockets=[sock]), daemon=True)
    thread.start()
    try:
        while not server.started:
            if not thread.is_alive() or monotonic() > deadline:
                raise RuntimeError("The game server did not start.")
            sleep(.05)
        open_or_show(f"http://127.0.0.1:{sock.getsockname()[1]}/")
        wait_until_closed()
    finally:
        server.should_exit = True
        thread.join(15)


def make_shortcuts() -> list[str]:
    """PowerShell writes them, since Windows has no simpler way. ``pythonw`` runs the app without a terminal."""
    def quoted(text: object) -> str:
        return "'" + str(text).replace("'", "''") + "'"

    script = f"""$ErrorActionPreference = 'Stop'
foreach ($folder in 'Desktop', 'Programs') {{
    $path = Join-Path ([Environment]::GetFolderPath($folder)) 'Catan AI.lnk'
    $link = (New-Object -ComObject WScript.Shell).CreateShortcut($path)
    $link.TargetPath = {quoted(Path(sys.executable).with_name("pythonw.exe"))}
    $link.Arguments = '-m catan.desktop'
    $link.WorkingDirectory = {quoted(REPO)}
    $link.IconLocation = {quoted(f"{ICON},0")}
    $link.Description = 'Play Catan against the AI'
    $link.Save()
    # The app's earlier name. Only our own link goes.
    $old = Join-Path ([Environment]::GetFolderPath($folder)) 'Tidehold.lnk'
    if ((Test-Path $old) -and (New-Object -ComObject WScript.Shell).CreateShortcut($old).Arguments -eq '-m catan.desktop') {{ Remove-Item $old }}
    $path
}}"""
    done = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                          capture_output=True, text=True, errors="replace")
    if done.returncode:
        raise OSError(done.stderr.strip() or "PowerShell could not make the shortcuts.")
    return done.stdout.splitlines()


def main() -> None:
    parser = argparse.ArgumentParser(description="Open Catan AI in a window of its own")
    parser.add_argument("--shortcut", action="store_true", help="Put an icon on the desktop and in the Start menu")
    if parser.parse_args().shortcut:
        print("\n".join(make_shortcuts()))
        return
    HOME.mkdir(parents=True, exist_ok=True)
    os.chdir(DATA)  # Saved games are found from here, and in the repository the models too.
    if sys.stderr is None:  # pythonw and the installed app have no terminal, so problems go to a file.
        sys.stdout = sys.stderr = open(LOG, "a", encoding="utf-8", buffering=1)
    try:
        run()
    except Exception as error:
        ctypes.WinDLL("user32").MessageBoxW(None, f"Catan AI could not open.\n\n{error}\n\nDetails: {LOG}", "Catan AI", 0x10)
        raise


if __name__ == "__main__":
    main()
