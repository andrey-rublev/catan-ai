"""The desktop app: it finds a running game, waits for its window and makes its shortcuts."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import socket
import struct
import subprocess
import sys
from threading import Thread

import pytest

if sys.platform != "win32":
    pytest.skip("The desktop app is for Windows", allow_module_level=True)

from catan import desktop


@pytest.fixture
def site():
    """A program on one of the app's ports. It is Tidehold if its manifest says so."""
    class Page(BaseHTTPRequestHandler):
        body = b'{"short_name": "Tidehold"}'

        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(self.body)

        def log_message(self, *_) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Page)
    Thread(target=server.serve_forever, daemon=True).start()
    yield Page, server.server_port
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("body, found", [(b'{"short_name": "Tidehold"}', True), (b'{"short_name": "Other"}', False),
                                         (b"[]", False), (b"<html>", False)])
def test_finds_only_tidehold(site, monkeypatch, body, found):
    page, port = site
    page.body = body
    monkeypatch.setattr(desktop, "PORTS", (port,))
    assert desktop.find_tidehold() == (f"http://127.0.0.1:{port}/" if found else None)


def test_takes_the_next_port_if_one_is_used(monkeypatch):
    with socket.socket() as used, socket.socket() as spare:
        used.bind(("127.0.0.1", 0))
        used.listen()
        spare.bind(("127.0.0.1", 0))
        free = spare.getsockname()[1]
        spare.close()
        monkeypatch.setattr(desktop, "PORTS", (used.getsockname()[1], free))
        with desktop.listen() as sock:
            assert sock.getsockname() == ("127.0.0.1", free)
        monkeypatch.setattr(desktop, "PORTS", (used.getsockname()[1],))
        with pytest.raises(RuntimeError, match="Other programs"):
            desktop.listen()


def wait(monkeypatch, shown) -> float:
    """Run the wait on a clock of its own. ``shown`` says whether a window is open at a time."""
    clock = [0.]
    monkeypatch.setattr(desktop, "windows", lambda: [1] if shown(clock[0]) else [])
    desktop.wait_until_closed(lambda: clock[0], lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    return clock[0]


def test_ends_soon_after_the_window_closes(monkeypatch):
    assert 20 < wait(monkeypatch, lambda t: 5 < t < 20) < 24


def test_a_short_gap_does_not_end_it(monkeypatch):
    assert wait(monkeypatch, lambda t: 1 < t < 20 and not 10 < t < 11.5) > 20


def test_says_so_if_no_window_opens(monkeypatch):
    with pytest.raises(RuntimeError, match="did not open"):
        wait(monkeypatch, lambda t: False)


def test_opening_it_again_shows_the_same_window(site, monkeypatch):
    shown = []
    monkeypatch.setattr(desktop, "PORTS", (site[1],))
    monkeypatch.setattr(desktop, "first_start", lambda: False)
    monkeypatch.setattr(desktop, "windows", lambda: [7])
    monkeypatch.setattr(desktop, "show", shown.append)
    monkeypatch.setattr(desktop, "open_window", lambda url: pytest.fail("opened a second window"))
    desktop.run()
    assert shown == [7]


def test_a_fast_second_start_waits_for_the_first_window(site, monkeypatch):
    shown, looks = [], iter([[], [], [7], [7]])
    monkeypatch.setattr(desktop, "PORTS", (site[1],))
    monkeypatch.setattr(desktop, "first_start", lambda: False)
    monkeypatch.setattr(desktop, "windows", lambda: next(looks))
    monkeypatch.setattr(desktop, "show", shown.append)
    monkeypatch.setattr(desktop, "open_window", lambda url: pytest.fail("opened a second window"))
    desktop.run()
    assert shown == [7]


def test_the_window_has_no_tabs_and_its_own_profile(monkeypatch):
    started = []
    monkeypatch.setattr(desktop, "find_browser", lambda: "msedge.exe")
    monkeypatch.setattr(subprocess, "Popen", lambda command, **_: started.extend(command))
    desktop.open_window("http://127.0.0.1:8000/")
    assert started[:3] == ["msedge.exe", "--app=http://127.0.0.1:8000/", f"--user-data-dir={desktop.PROFILE}"]


def test_shortcuts_start_it_without_a_terminal(monkeypatch):
    ran = []

    def powershell(command, **_):
        ran.append(command[-1])
        return subprocess.CompletedProcess(command, 0, "C:\\Desktop\\Tidehold.lnk\n", "")

    monkeypatch.setattr(subprocess, "run", powershell)
    assert desktop.make_shortcuts() == ["C:\\Desktop\\Tidehold.lnk"]
    assert "pythonw.exe'" in ran[0] and "'-m catan.desktop'" in ran[0] and str(desktop.ICON) in ran[0]


def test_the_icon_has_every_size_windows_asks_for():
    data = desktop.ICON.read_bytes()
    count = struct.unpack_from("<3H", data)[2]
    assert {data[6 + 16 * n] or 256 for n in range(count)} >= {16, 32, 48, 256}
