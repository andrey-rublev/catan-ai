"""The queue must notice other people's work and never its own."""
import http.client
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import pc_queue as queue


def row(i, p, n, t, c=""):
    return dict(i=i, p=p, n=n, t=t, c=c)


def busy(before, after, seconds, ours, card):
    return queue.others(after, queue.usage(before, after, seconds), ours, card)


def test_only_other_work_counts():
    script = r"C:\Users\me\geoguessr-AI\.venv\Scripts\python.exe C:/tmp/embed3.py rounds"
    before = [row(1, 0, "python.exe", 0), row(2, 1, "python.exe", 0), row(3, 2, "python.exe", 0), row(4, 0, "python.exe", 0, script),
              row(5, 0, "MsMpEng.exe", 0), row(6, 0, "chrome.exe", 0)]
    after = [dict(r, t=t) for r, t in zip(before, (0, 10, 10, 10, 30, 3))]
    ours = queue.tree(after, 1)
    assert ours == {1, 2, 3}
    assert busy(before, after, 10., ours, set()) == ["python embed3.py (geoguessr-AI)"]
    assert busy(before, before, 10., ours, {4, 6, 2}) == ["python embed3.py (geoguessr-AI)"]
    assert busy(before, before, 10., ours, set()) == []


def test_a_new_process_with_an_old_number_is_not_busy():
    assert busy([row(4, 0, "a.exe", 5)], [row(4, 0, "b.exe", 90)], 10., set(), set()) == []


HAVE = dict(cpu=30, ram=26, gpu=1)


def job(name, cpu=None, ram=4, gpu=False, pauses=True, hours=None, spent=0):
    return dict(name=name, cpu=cpu, ram=ram, gpu=gpu, pauses=pauses, hours=hours, spent=spent * 3600)


def test_what_runs_together():
    big, card, card2 = job("big", 26, 16), job("card", 4, 8, True), job("card2", 2, 2, True)
    names, why = queue.plan([big, card, card2], set(), HAVE)
    assert names == ["big", "card"] and "graphics card" in why["card2"]
    # A job that says nothing gets the whole PC, and one that asks for more than there is can still run alone.
    assert queue.plan([job("any"), card], set(), HAVE)[0] == ["any"]
    assert queue.plan([job("huge", 99, 99)], set(), HAVE)[0] == ["huge"]
    assert queue.plan([job("a", 8, 20), job("b", 8, 20)], set(), HAVE)[0] == ["a"]  # Memory counts too.


def test_small_jobs_never_hold_up_a_big_one():
    first, big, small, card = job("first", 20), job("big", 28), job("small", 4, pauses=False), job("card", 2, 4, True, pauses=False)
    names, why = queue.plan([first, big, small, card], {"first"}, HAVE)
    assert names == ["first", "card"]  # The card's job fits beside both.
    assert "doesn't delay big" in why["small"]
    assert queue.plan([big, small, card], {"card"}, HAVE)[0] == ["card", "big"]


def test_small_jobs_use_room_that_a_big_one_cannot_use_yet():
    first, big = job("first", 22, hours=12, spent=2), job("big", 26, hours=15)
    starts = lambda small, first=first: "small" in queue.plan([first, big, small], {"first"}, HAVE)[0]
    # One that can pause always may, and makes room as soon as the big one's turn comes.
    small = job("small", 6, hours=30)
    assert starts(small)
    assert queue.plan([first, big, small], {"first", "small"}, HAVE)[0] == ["first", "small"]
    names, why = queue.plan([big, small], {"small"}, HAVE)
    assert names == ["big"] and "Waiting for big" in why["small"]
    # One that can't pause has to be done by then.
    assert starts(job("small", 6, pauses=False, hours=9))
    assert not starts(job("small", 6, pauses=False, hours=11))
    assert not starts(job("small", 6, pauses=False))
    assert not starts(job("small", 6, pauses=False, hours=1, spent=2))  # Its estimate was wrong.
    assert not starts(job("small", 6, pauses=False, hours=1), job("first", 22))  # Nobody knows when the first one ends.
    # The turn comes when enough jobs have ended, not when the last one has.
    quick, slow = job("quick", 20, hours=1), job("slow", 4, hours=50)
    late = job("small", 6, pauses=False, hours=3)
    assert queue.plan([quick, slow, big, late], {"quick", "slow"}, HAVE)[0] == ["quick", "slow"]
    assert queue.plan([quick, slow, big, dict(late, hours=.5)], {"quick", "slow"}, HAVE)[0] == ["quick", "slow", "small"]


def test_a_job_that_is_almost_done_finishes_first():
    tune, big = job("tune", 4, 8, True, hours=90), job("big", 26, 16, hours=15)
    check = job("check", 4, hours=.2, spent=.1)
    names, why = queue.plan([tune, big, check], {"tune", "check"}, HAVE)
    assert names == ["tune", "check"] and "check to finish" in why["big"] and "check" not in why
    # Also after everything was paused, but it never pauses a job that runs.
    assert queue.plan([tune, big, check], set(), HAVE)[0] == ["check", "tune"]
    assert queue.plan([tune, big, check], {"tune", "big"}, HAVE)[0] == ["tune", "big"]
    # Not when it has long to go, takes longer than it said, gave no estimate or never started.
    for other in (dict(hours=2), dict(spent=3600), dict(hours=None)):
        assert queue.plan([tune, big, check | other], {"tune", "check"}, HAVE)[0] == ["tune", "big"]
    assert queue.plan([tune, big, check | dict(spent=0)], {"tune"}, HAVE)[0] == ["tune", "big"]
    # Others can't use the wait to push the big one back further.
    more, long = job("more", 4, hours=.3), job("long", 4, hours=2, spent=1)
    assert queue.plan([tune, big, check, more, long], {"tune", "check", "long"}, HAVE)[0] == ["tune", "check"]
    # One that someone put first takes over at once.
    assert queue.plan([big | dict(urgent=True), tune, check], {"tune", "check"}, HAVE)[0] == ["big", "tune"]


def test_a_job_put_in_front_takes_over_unless_the_other_cannot_pause():
    assert queue.plan([job("urgent", 28), job("old", 28)], {"old"}, HAVE)[0] == ["urgent"]
    assert queue.plan([job("urgent", 28), job("old", 28, pauses=False)], {"old"}, HAVE)[0] == ["old"]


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
    assert "2. waiting  a  [whole PC]  first one" in capsys.readouterr().out
    do("add", "d", "z.exe", "--cpu", "4", "--gpu", "--hours", "2")
    queue.write("status.json", dict(at=queue.now(), running=["c"], why={}, have=HAVE))
    queue.change("up", "d")
    queue.change("clear")
    assert [j["name"] for j in queue.read("jobs.json", [])] == ["c"]  # The running job stays.
    queue.change("undo")
    assert [j["name"] for j in queue.read("jobs.json", [])] == ["c", "d", "a"]
    with pytest.raises(SystemExit):
        queue.change("drop", "c")


def test_free_space_is_shown(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(queue, "QUEUE", tmp_path)
    monkeypatch.setattr(queue.shutil, "disk_usage", lambda path: type("Disk", (), dict(total=2000 * 2**30, free=500 * 2**30)))
    assert queue.snapshot()["disk"] == dict(drive=queue.ROOT.drive, free=500., total=2000.)
    queue.show()
    assert "500 of 2000 GB free" in capsys.readouterr().out


def test_running_jobs_are_never_called_paused(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(queue, "QUEUE", tmp_path)

    def said(running, state):
        queue.write("jobs.json", [dict(name=n, command="x", note="", cpu=2) for n in ("a", "b")])
        queue.write("status.json", dict(at=queue.now(), running=running, state=state, other=["a game"], rest=540, why={}, have=HAVE))
        queue.show()
        return capsys.readouterr().out.splitlines()[1].strip()

    assert said(["a", "b"], "quiet") == said(["a", "b"], "busy") == said(["a"], "ok") == "running"
    assert said(["a"], "quiet").startswith("running, the waiting jobs need")
    assert said([], "quiet") == "paused, waiting for 9 more quiet minutes" and "a game" in said([], "busy")


def test_claude_and_codex_limits(tmp_path, monkeypatch, capsys):
    text = ("You are using your subscription\n\nCurrent session: 20% used · 1h 19m of 5h · resets Dec 27, 2:30pm (America/New_York)\n"
            "Current week (all models): 46% used · day 6 of 7 · resets Dec 28, 11pm (America/New_York)\n\nLast 24h: 91% used")
    claude = queue.claude_limits(dict(result=text, num_turns=0, total_cost_usd=0))
    assert claude == [dict(name="5-hour", used=20, resets="Dec 27, 2:30pm"), dict(name="Weekly", used=46, resets="Dec 28, 11pm")]
    at = queue.datetime(2026, 12, 27, 0, 5).timestamp()
    windows = dict(primary=dict(usedPercent=77, windowDurationMins=300, resetsAt=at), secondary=dict(usedPercent=13, windowDurationMins=10080, resetsAt=at))
    assert queue.codex_limits(dict(rateLimits=windows))[0] == dict(name="5-hour", used=77, resets="Dec 27, 12:05am")
    with pytest.raises(ValueError, match="free plan"):
        queue.codex_limits(dict(rateLimits=dict(primary=dict(usedPercent=0, windowDurationMins=43200), secondary=None, planType="free")))

    monkeypatch.setattr(queue, "QUEUE", tmp_path)

    def fail():
        raise OSError("no such program")

    queue.look_at_limits(dict(Claude=lambda: claude, Codex=fail))
    queue.look_at_limits(dict(Claude=fail))
    usage = queue.snapshot()["usage"]
    assert usage["Claude"]["limits"] == claude and usage["Claude"]["at"] and "did not answer" in usage["Claude"]["problem"]  # The last numbers stay.
    assert usage["Codex"]["limits"] == []
    queue.show()
    assert "Claude: 5-hour 20% used, resets Dec 27, 2:30pm; Weekly 46% used" in capsys.readouterr().out


def test_limits_are_never_asked_of_a_model_twice(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "QUEUE", tmp_path)
    askers = dict(Claude=lambda: queue.claude_limits(dict(result="Hello", num_turns=1, total_cost_usd=.2)))
    queue.look_at_limits(askers)
    assert askers == {} and "stopped asking" in queue.read("usage.json", {})["Claude"]["problem"]


def test_moving_waiting_jobs_never_pauses_a_running_one(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "QUEUE", tmp_path)

    def start(*jobs, running):
        queue.write("jobs.json", list(jobs))
        queue.write("status.json", dict(at=queue.now(), running=running, state="ok", why={}, have=HAVE))

    names = lambda: [j["name"] for j in queue.read("jobs.json", [])]
    runs = lambda: queue.plan(queue.read("jobs.json", []), {"first", "small"}, HAVE)[0]
    # "small" started ahead of "big", which waits. "mid" would fit in its place.
    start(job("first", 20), job("big", 26), job("small", 4), job("mid", 8), running=["first", "small"])
    assert [j["name"] for j in queue.snapshot()["jobs"]] == ["first", "small", "big", "mid"]
    queue.change("up", "mid")
    assert names() == ["first", "small", "mid", "big"] and {"first", "small"} <= set(runs())
    queue.change("up", "mid")  # It is the first of those that wait.
    queue.change("up", "small")  # Running jobs do not move.
    assert names() == ["first", "small", "mid", "big"]
    queue.change("down", "mid")
    assert names() == ["first", "small", "big", "mid"]

    # Only "first" may pause running jobs, and the page knows which.
    asked = {j["name"]: j["first"] for j in queue.snapshot()["jobs"] if not j["running"]}
    assert asked["mid"] == dict(starts=True, stops=["small"]) and asked["big"] == dict(starts=True, stops=["first"])
    queue.change("first", "big")
    assert names()[0] == "big" and "first" not in runs()
    start(job("fixed", 20, pauses=False), job("big", 26), running=["fixed"])
    assert queue.snapshot()["jobs"][1]["first"] == dict(starts=False, stops=[])


def test_other_websites_cannot_use_the_page(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "QUEUE", tmp_path)
    server = queue.ThreadingHTTPServer(("127.0.0.1", 0), queue.Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def ask(method, path, body=None, **headers):
        line = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        line.request(method, path, body, {"Host": f"localhost:{port}"} | headers)
        answer = line.getresponse()
        return answer.status, answer.read()

    try:
        assert ask("GET", "/")[0] == 200 and json.loads(ask("GET", "/state")[1])["jobs"] == []
        assert ask("GET", "/state", Host="evil.example")[0] == 403
        queue.write("hosts.json", ["my-pc"])
        assert ask("GET", "/state", Host="my-pc")[0] == 200 and ask("GET", "/state", Host="evil.example")[0] == 403
        assert ask("POST", "/do", '{"action": "hold"}')[0] == 403 and not (tmp_path / "hold").exists()
        assert ask("POST", "/do", '{"action": "hold"}', **{"X-Queue": "1"})[0] == 200 and (tmp_path / "hold").exists()
        assert ask("POST", "/do", '{"action": "format"}', **{"X-Queue": "1"})[0] == 400
        assert ask("GET", "/log?name=../jobs")[1] == b""
    finally:
        server.shutdown()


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
              "q.serve = q.watch_limits = lambda: None; q.others = lambda *a: ['a game'] if (q.QUEUE / 'busy').exists() else []\nq.run()")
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
            return dict(running=None, other=[])

    try:
        until(lambda: (tmp_path / "starts").exists() and status()["running"] == ["count"])
        (tmp_path / "busy").touch()
        until(lambda: status()["running"] == [] and status()["other"] == ["a game"])
        assert len(json.loads((tmp_path / "jobs.json").read_text())) == 1  # Still first in line.
        (tmp_path / "busy").unlink()
        until(lambda: (tmp_path / "done.json").exists())
        assert (tmp_path / "starts").read_text() == "xx"
        assert json.loads((tmp_path / "done.json").read_text())[0]["code"] == 0
    finally:
        subprocess.run(["taskkill", "/PID", str(loop.pid), "/T", "/F"], capture_output=True)
        loop.wait(30)


@pytest.mark.skipif(sys.platform != "win32", reason="the queue runs on Windows")
def test_one_job_can_restart_alone(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(queue, "QUEUE", tmp_path)
    (tmp_path / "job.py").write_text("import pathlib,sys,time; pathlib.Path(sys.argv[1]).open('a').write('x'); time.sleep(300)")
    entry = lambda name, **k: dict(name=name, command=f'"{sys.executable}" job.py {name}', note="", folder=str(tmp_path), cpu=1, ram=1, **k)
    queue.write("jobs.json", [entry("one"), entry("two"), entry("fixed", pauses=False), dict(entry("later"), cpu=999)])
    loop = subprocess.Popen([sys.executable, "-c", f"import sys, pathlib; sys.path.insert(0, {str(Path(queue.__file__).parent)!r}); import pc_queue as q\n"
        f"q.ROOT = q.QUEUE = pathlib.Path({str(tmp_path)!r}); q.EVERY, q.QUIET = .2, 0; q.room = lambda: dict(cpu=30, ram=26, gpu=1)\n"
        "q.serve = q.watch_limits = lambda: None; q.others = lambda *a: ['a game'] if (q.QUEUE / 'busy').exists() else []; q.LOOKS = 10 ** 6\nq.run()"])
    starts = lambda name: len((tmp_path / name).read_text()) if (tmp_path / name).exists() else 0

    def until(true):
        end = time.monotonic() + 40
        while not true():
            assert time.monotonic() < end and loop.poll() is None
            time.sleep(.1)

    try:
        until(lambda: starts("one") == starts("two") == starts("fixed") == 1 and len(queue.read("status.json", {}).get("running", [])) == 3)
        for name, reason in dict(fixed="cannot pause", later="not running", nothing="no job called").items():
            with pytest.raises(SystemExit, match=reason):
                queue.change("restart", name)
        # While it could not start again, it is not stopped either.
        (tmp_path / "busy").touch()
        until(lambda: queue.read("status.json", {})["state"] == "busy")
        queue.change("restart", "one")
        time.sleep(2)
        queue.show()
        assert starts("one") == 1 and "RESTARTING  one" in capsys.readouterr().out
        (tmp_path / "busy").unlink()
        until(lambda: starts("one") == 2)
        until(lambda: not any(j.get("restart") for j in queue.read("jobs.json", [])))
        time.sleep(2)
        assert [starts(n) for n in ("one", "two", "fixed", "later")] == [2, 1, 1, 0]
        assert [j["name"] for j in queue.read("jobs.json", [])] == ["one", "two", "fixed", "later"] and not (tmp_path / "done.json").exists()
    finally:
        subprocess.run(["taskkill", "/PID", str(loop.pid), "/T", "/F"], capture_output=True)
        loop.wait(30)


@pytest.mark.skipif(sys.platform != "win32", reason="the queue runs on Windows")
def test_the_quiet_minutes_can_be_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "QUEUE", tmp_path)
    queue.write("jobs.json", [dict(name="quick", command="echo hi", note="", folder=str(tmp_path))])
    (tmp_path / "busy").touch()
    loop = subprocess.Popen([sys.executable, "-c", f"import sys, pathlib; sys.path.insert(0, {str(Path(queue.__file__).parent)!r}); import pc_queue as q\n"
        f"q.ROOT = q.QUEUE = pathlib.Path({str(tmp_path)!r}); q.EVERY, q.QUIET = .2, 3600\n"
        "q.serve = q.watch_limits = lambda: None; q.others = lambda *a: ['a game'] if (q.QUEUE / 'busy').exists() else []\nq.run()"])

    def until(state):
        end = time.monotonic() + 40
        while queue.read("status.json", {}).get("state") != state:
            assert time.monotonic() < end and loop.poll() is None
            time.sleep(.1)

    try:
        until("busy")
        (tmp_path / "busy").unlink()
        until("quiet")
        assert not (tmp_path / "done.json").exists() and not queue.snapshot()["soon"]
        (tmp_path / "busy").touch()
        until("busy")
        queue.change("now")
        time.sleep(3)
        assert queue.snapshot()["soon"] and not (tmp_path / "done.json").exists()  # Other work still goes first.
        (tmp_path / "busy").unlink()
        until("ok")
        end = time.monotonic() + 30
        while not (tmp_path / "done.json").exists():
            assert time.monotonic() < end
            time.sleep(.1)
        assert not (tmp_path / "now").exists()
        queue.change("now")
        queue.change("hold")
        assert not queue.snapshot()["soon"]
    finally:
        subprocess.run(["taskkill", "/PID", str(loop.pid), "/T", "/F"], capture_output=True)
        loop.wait(30)
