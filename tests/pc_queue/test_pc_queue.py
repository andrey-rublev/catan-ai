"""The queue must notice other people's work and never its own."""
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import pc_queue as queue


def row(i, p, n, t, c=""):
    return dict(i=i, p=p, n=n, t=t, c=c)


def test_only_other_work_counts():
    script = r"C:\Users\me\geoguessr-AI\.venv\Scripts\python.exe C:/tmp/embed3.py rounds"
    before = [row(1, 0, "python.exe", 0), row(2, 1, "python.exe", 0), row(3, 2, "python.exe", 0), row(4, 0, "python.exe", 0, script),
              row(5, 0, "MsMpEng.exe", 0), row(6, 0, "chrome.exe", 0)]
    after = [dict(r, t=t) for r, t in zip(before, (0, 10, 10, 10, 30, 3))]
    ours = queue.tree(after, 1)
    assert ours == {1, 2, 3}
    assert queue.others(before, after, 10., ours, set()) == ["python embed3.py (geoguessr-AI)"]
    assert queue.others(before, before, 10., ours, {4, 6, 2}) == ["python embed3.py (geoguessr-AI)"]
    assert queue.others(before, before, 10., ours, set()) == []


def test_a_new_process_with_an_old_number_is_not_busy():
    assert queue.others([row(4, 0, "a.exe", 5)], [row(4, 0, "b.exe", 90)], 10., set(), set()) == []


def test_jobs_keep_their_order(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(queue, "QUEUE", tmp_path)

    def do(*words):
        monkeypatch.setattr(sys, "argv", ["pc_queue.py", *words])
        queue.main()

    do("add", "a", "x.exe --n 1", "--note", "first one")
    do("add", "b", "y.exe")
    do("add", "c", "z.exe", "--first")
    do("drop", "b")
    assert [j["name"] for j in queue.read("jobs.json", [])] == ["c", "a"]
    do("hold")
    assert (tmp_path / "hold").exists()
    do("go")
    assert not (tmp_path / "hold").exists()
    assert "2. waiting  a  first one" in capsys.readouterr().out


@pytest.mark.skipif(sys.platform != "win32", reason="the queue runs on Windows")
def test_a_job_makes_room_and_comes_back(tmp_path):
    """The real loop with a real job that counts its starts. Only the look at other programs is replaced, by a file."""
    job = "import pathlib,time; p=pathlib.Path('starts'); p.open('a').write('x'); time.sleep(0 if p.stat().st_size > 1 else 60)"
    (tmp_path / "job.py").write_text(job)
    queue.QUEUE, saved = tmp_path, queue.QUEUE
    try:
        queue.write("jobs.json", [dict(name="count", command=f'"{sys.executable}" job.py', note="", folder=str(tmp_path))])
    finally:
        queue.QUEUE = saved
    runner = (f"import sys, pathlib; sys.path.insert(0, {str(Path(queue.__file__).parent)!r}); import pc_queue as q\n"
              f"q.ROOT = q.QUEUE = pathlib.Path({str(tmp_path)!r}); q.EVERY, q.QUIET = .2, 0\n"
              "q.on_graphics = set; q.others = lambda *a: ['a game'] if (q.QUEUE / 'busy').exists() else []\nq.run()")
    loop = subprocess.Popen([sys.executable, "-c", runner])

    def until(true):
        end = time.monotonic() + 60
        while not true():
            assert time.monotonic() < end and loop.poll() is None
            time.sleep(.1)

    def status():
        try:
            return json.loads((tmp_path / "status.json").read_text())
        except (OSError, ValueError):
            return dict(running=None, why="")

    try:
        until(lambda: (tmp_path / "starts").exists() and status()["running"] == "count")
        (tmp_path / "busy").touch()
        until(lambda: status()["running"] is None and "a game" in status()["why"])
        assert len(json.loads((tmp_path / "jobs.json").read_text())) == 1  # Still first in line.
        (tmp_path / "busy").unlink()
        until(lambda: (tmp_path / "done.json").exists())
        assert (tmp_path / "starts").read_text() == "xx"
        assert json.loads((tmp_path / "done.json").read_text())[0]["code"] == 0
    finally:
        subprocess.run(["taskkill", "/PID", str(loop.pid), "/T", "/F"], capture_output=True)
        loop.wait(30)
