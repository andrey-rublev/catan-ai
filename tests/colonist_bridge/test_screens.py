from subprocess import CompletedProcess, TimeoutExpired
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from catan.bridge import screens
from catan.server.app import create_app


@pytest.mark.parametrize("n", [1, 2, 3])
def test_screen_commands(n: int) -> None:
    assert screens.ports(n) == (5900+n, 6080+n, 9220+n)
    assert screens.viewer(n) == f"http://localhost:608{n}/vnc.html?autoconnect=1&resize=scale"
    command = ["wsl.exe", "-d", "Ubuntu", "-e", "bash", "scripts/wsl_screen.sh", "--screen", str(n)]
    assert screens.screen_command(n) == command
    assert screens.screen_command(n, True) == command + ["--stop"]


@pytest.mark.parametrize("n", [0, 4, True, "1 & exit"])
def test_invalid_screen(n: object) -> None:
    with pytest.raises(ValueError):
        screens.screen_command(n)


def test_setup_detection_and_visible_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    with patch.object(screens.shutil, "which", return_value=None):
        assert not screens.detect()["wsl"]
    with patch.object(screens.shutil, "which", return_value="wsl.exe"), patch.object(
        screens.subprocess, "run"
    ) as run:
        run.return_value = CompletedProcess([], 0, b"Debian\n")
        assert not screens.detect()["ubuntu"]
        ubuntu = CompletedProcess([], 0, "Ubuntu\r\n".encode("utf-16-le"))
        run.side_effect = [ubuntu, CompletedProcess([], 1)]
        assert screens.detect() == dict(wsl=True, ubuntu=True, ready=False, error="")
        run.side_effect = [ubuntu, CompletedProcess([], 0)]
        assert screens.detect()["ready"]
        assert run.call_args.args[0][-2:] == ["scripts/wsl_screen.sh", "--check"]
        run.side_effect = TimeoutExpired("wsl", 45)
        assert screens.detect()["error"]
    monkeypatch.setattr(screens.subprocess, "CREATE_NEW_CONSOLE", 16, raising=False)
    with patch.object(screens.subprocess, "Popen") as start:
        screens.setup("install")
        assert start.call_args.args[0][-4:] == ["wsl.exe", "--install", "-d", "Ubuntu"]
        screens.setup("setup")
        assert start.call_args.args[0][-6:] == screens.UBUNTU + ["scripts/wsl_setup.sh"]
        assert start.call_args.kwargs == dict(cwd=screens.ROOT, creationflags=16)


def test_local_only() -> None:
    with TestClient(create_app(), client=("127.0.0.1", 9000), base_url="http://localhost") as http:
        assert http.get("/api/bridge").status_code == 403
        http.headers["x-tidehold"] = "bridge"
        assert http.get("/api/bridge").json() == []
        assert http.post("/api/bridge/setup/install", headers={"Origin": "https://other.invalid"}).status_code == 403
        assert http.get("/api/bridge", headers={"Host": "example.org"}).status_code == 403
        assert http.post("/api/bridge", json={"name": "AI", "room": "ABCD"}).status_code == 422
