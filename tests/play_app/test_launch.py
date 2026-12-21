"""Exercise --open without opening a window or reserving the user's port."""
from pathlib import Path
import sys
from urllib.request import urlopen

import pytest
import uvicorn

from catan.server import __main__ as launch


def test_first_build_and_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dist = tmp_path / "dist"
    monkeypatch.setattr(launch, "DIST", dist)
    monkeypatch.setattr(launch.shutil, "which", lambda _: "npm")
    commands = []
    monkeypatch.setattr(launch.subprocess, "run", lambda args, **kw: commands.append(args))
    launch.prepare_web()
    assert commands == [["npm", "ci"], ["npm", "run", "build"]]
    dist.mkdir()
    (dist / "index.html").write_text("ready")
    launch.prepare_web()
    assert len(commands) == 2


@pytest.mark.skipif(not (launch.DIST / "index.html").exists(), reason="Build web first")
def test_open_when_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    server_type = uvicorn.Server
    instances = []

    def local(config: uvicorn.Config) -> uvicorn.Server:
        assert (config.host, config.port) == ("127.0.0.1", 8000)
        config.port = 0
        server = server_type(config)
        instances.append(server)
        return server

    opened = []

    def browser(url: str) -> None:
        server = instances[0]
        try:
            assert server.started and url == "http://127.0.0.1:8000/"
            port = server.servers[0].sockets[0].getsockname()[1]
            with urlopen(f"http://127.0.0.1:{port}/", timeout=5) as response:
                assert b"Tidehold" in response.read()
            opened.append(url)
        finally:
            server.should_exit = True

    monkeypatch.delenv("TIDEHOLD_SAVES", raising=False)
    monkeypatch.setattr(sys, "argv", ["catan.server", "--open"])
    monkeypatch.setattr(launch, "prepare_web", lambda: None)
    monkeypatch.setattr(uvicorn, "Server", local)
    monkeypatch.setattr(launch.webbrowser, "open", browser)
    launch.main()
    assert len(opened) == 1
