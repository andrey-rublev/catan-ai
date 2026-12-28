"""A queue for heavy jobs on the training PC that stays out of the way of everything else running there.

Jobs run side by side while the processor, the memory and the graphics card have room for all of them, so a processor job and a
graphics job can share the PC. When a program from outside the queue starts real work, the running jobs are stopped at once and go
on later. **So a queued job must resume from its own files.** One that cannot needs --no-pause: it still waits for its turn, but
then runs to the end. Any project can use the queue, not only this one.

    python tools/pc_queue.py --pc app                                  # from the laptop: the queue in a window
    python tools/pc_queue.py --pc show                                 # or as text
    python tools/pc_queue.py --pc add NAME "COMMAND" --cpu 28 --ram 16 --hours 18 --note "..."
    python tools/pc_queue.py --pc add NAME "COMMAND" --cpu 4 --gpu --ram 8 --hours 2 --folder "C:\\path\\to\\another\\project"
    python tools/pc_queue.py --pc set NAME --hours 12                  # change what is known about a job
    python tools/pc_queue.py --pc drop NAME                            # a waiting job
    python tools/pc_queue.py --pc restart NAME                         # stop one running job and start it again, with changed code for example
    python tools/pc_queue.py --pc now                                  # do not wait for the quiet minutes after other work
    python tools/pc_queue.py --pc hold                                 # pause everything until "go"
    python tools/pc_queue.py --pc go
    python tools/pc_queue.py --pc start                                # start the runner, after a reboot for example

A job without --cpu gets the whole PC. New jobs go to the end; --first puts one in front and pauses what is in its way.
A job further down uses room that the ones before it have to wait for anyway, so give --hours: a job that cannot pause needs it for that.
Without ``--pc`` the same commands act on this computer. State is in ``runs/queue/``. A job's output goes to ``runs/queue/NAME.log``.
"""
from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
import ctypes
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from threading import Thread, Timer
from time import monotonic, sleep
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "runs" / "queue"
PORT = 8799
EVERY = 15  # seconds between looks
CORES = 1.  # processor threads that one other program must use to count as real work
LOOKS = 2  # busy looks in a row before the jobs are paused
QUIET = 600  # seconds without other work before jobs start or go on
ALMOST = .5  # a started job with fewer hours left than this may finish before another one takes its room
ASK = 300  # seconds between looks at the Claude and Codex limits
SPARE_CPU, SPARE_RAM = 2, 5  # threads and GB that jobs never get, so that the PC stays usable
# Windows' own chores, which come and go by themselves.
CHORES = {"idle", "system", "registry", "memory compression", "msmpeng", "tiworker", "trustedinstaller", "searchindexer", "dwm", "wmiprvse",
          "compattelrunner", "svchost", "nvidia-smi", "powershell", "sshd", "csrss", "mousocoreworker"}
LIST = """$c=@{}; Get-Process | % { $c[$_.Id]=$_.CPU }
Get-CimInstance Win32_Process | % { [pscustomobject]@{i=$_.ProcessId;p=$_.ParentProcessId;n=$_.Name;t=[double]$c[[int]$_.ProcessId];c="$($_.CommandLine)"} } |
ConvertTo-Json -Compress"""
HIDDEN = dict(creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def powershell(script: str) -> str:
    return subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=60, **HIDDEN).stdout


def programs() -> list[dict]:
    """Every process, with the processor time it has used."""
    for tries in range(5):
        try:
            return json.loads(powershell(LIST), strict=False)  # Command lines can hold line breaks.
        except (ValueError, subprocess.TimeoutExpired):
            if tries == 4:
                raise
            sleep(2)


# Files. The runner, its web page and the command line all change the list of jobs, so every change holds a lock.

def read(name: str, default):
    path = QUEUE / name
    for _ in range(20):
        try:
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default
        except PermissionError:  # Windows, while another process replaces it.
            sleep(.05)
    return default


def write(name: str, value) -> None:
    QUEUE.mkdir(parents=True, exist_ok=True)
    part = QUEUE / f"{name}.{os.getpid()}.part"
    part.write_text(json.dumps(value, indent=1), encoding="utf-8")
    for tries in range(20):
        try:
            part.replace(QUEUE / name)
            return
        except PermissionError:
            if tries == 19:
                raise
            sleep(.05)


@contextmanager
def only_one(name: str, wait: bool = True):
    import msvcrt

    QUEUE.mkdir(parents=True, exist_ok=True)
    with (QUEUE / name).open("a+") as file:
        for tries in range(200):
            try:
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if not wait or tries == 199:
                    raise SystemExit("the queue is already running" if not wait else "the queue is busy, try again")
                sleep(.05)
        try:
            yield
        finally:
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)


@contextmanager
def editing():
    """The list of jobs, saved at the end if it changed."""
    with only_one("edit"):
        jobs = read("jobs.json", [])
        before = json.dumps(jobs)
        yield jobs
        if json.dumps(jobs) != before:
            write("jobs.json", jobs)


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


# Which jobs run

def room() -> dict:
    """What jobs may use together."""
    return dict(cpu=max(1, (os.cpu_count() or 4) - SPARE_CPU), ram=max(1, round(memory()[1]) - SPARE_RAM), gpu=1)


def needs(job: dict, have: dict) -> dict:
    """A job that asks for nothing in particular gets everything."""
    if not job.get("cpu"):
        return dict(have)
    return dict(cpu=min(job["cpu"], have["cpu"]), ram=min(job.get("ram") or 4, have["ram"]), gpu=int(bool(job.get("gpu"))))


def hours_left(job: dict, over: float) -> float:
    """By the job's own estimate, or ``over`` if it gave none or has already taken longer."""
    left = (job.get("hours") or 0) - job.get("spent", 0) / 3600
    return left if left > 0 else over


def fit(jobs: list[dict], have: dict) -> bool:
    return all(sum(needs(j, have)[k] for j in jobs) <= have[k] for k in have)


def plan(jobs: list[dict], running: set[str], have: dict) -> tuple[list[str], dict[str, str]]:
    """The jobs that should run now, and why each other one waits.

    A job that is almost done finishes before one that hasn't started yet takes its room, unless someone put that one first by hand.
    Nothing else starts in the meantime that priority alone wouldn't start, so the wait stays short."""
    names, why = by_priority(jobs, running, have)
    starting = [j for j in jobs if j["name"] in names and j["name"] not in running]
    chosen = [j for j in jobs if j["name"] in names and j["name"] in running]
    if any(j.get("urgent") for j in starting):
        return names, why
    last = []
    for job in sorted(jobs, key=lambda j: j["name"] not in running):
        if job["name"] not in names and (job["name"] in running or job.get("spent")) and 0 < hours_left(job, 0) <= ALMOST and fit([*chosen, *last, job], have):
            last.append(job)
    if not last:
        return names, why
    chosen += last
    for job in last:
        why.pop(job["name"], None)
    for job in starting:
        if fit([*chosen, job], have):
            chosen.append(job)
        else:
            why[job["name"]] = f"Waiting for {' and '.join(j['name'] for j in last)} to finish, almost done"
    return [j["name"] for j in chosen], why


def by_priority(jobs: list[dict], running: set[str], have: dict) -> tuple[list[str], dict[str, str]]:
    """The jobs that should run now, in order, and why each other one waits.

    Room that a waiting job can't use yet goes to the jobs after it, as long as they don't make it wait longer: they can pause
    when its turn comes, or should be done by then, or could run beside it."""
    fits = lambda some: fit(some, have)
    chosen = [j for j in jobs if j["name"] in running and not j.get("pauses", True)]
    fixed, blocked, why = len(chosen), [], {}

    def delays(job: dict, waiting: dict, ahead: int) -> bool:
        """Whether starting ``job`` could keep ``waiting`` from starting once the first ``ahead`` chosen jobs make room."""
        if job.get("pauses", True):
            return False
        users, turn = sorted(chosen[:ahead], key=lambda j: hours_left(j, 0)), 0.
        while users and not fits([*users, waiting]):
            turn = hours_left(users.pop(0), 0)
        stay = [j for j in [*chosen[ahead:], job] if not j.get("pauses", True) and hours_left(j, float("inf")) > turn]
        return job in stay and not fits([waiting, *stay])

    for job in jobs:
        if job in chosen[:fixed]:
            continue
        if not fits([*chosen, job]):
            left = {k: have[k] - sum(needs(j, have)[k] for j in chosen) for k in have}
            want = needs(job, have)
            short = [k for k in ("gpu", "cpu", "ram") if want[k] > left[k]]
            words = dict(gpu="the graphics card", cpu=f"{want['cpu']} processor threads", ram=f"{want['ram']} GB of memory")
            users = [j["name"] for j in chosen if any(needs(j, have)[k] for k in short)]
            why[job["name"]] = f"Waiting for {' and '.join(users) or 'room'} to free up {', '.join(words[k] for k in short) if job.get('cpu') else 'the whole PC'}"
            blocked.append((job, len(chosen)))
        elif job["name"] not in running and (late := next((b for b, n in blocked if delays(job, b, n)), None)):
            why[job["name"]] = f"Waiting so that it doesn't delay {late['name']}"
            blocked.append((job, len(chosen)))
        else:
            chosen.append(job)
    return [j["name"] for j in chosen], why


# What the PC is doing

def memory() -> tuple[float, float]:
    """Gigabytes in use and in all."""
    class Status(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(f"n{i}", ctypes.c_ulonglong) for i in range(7)]

    s = Status(size=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return (s.n0 - s.n1) / 2**30, s.n0 / 2**30


def storage() -> dict:
    """Gigabytes free and in all on the drive that holds the queue."""
    disk = shutil.disk_usage(ROOT)
    return dict(drive=ROOT.drive, free=round(disk.free / 2**30, 1), total=round(disk.total / 2**30, 1))


def graphics() -> dict | None:
    try:
        ask = lambda *what: subprocess.run(["nvidia-smi", *what], capture_output=True, text=True, timeout=30, **HIDDEN).stdout
        name, load, used, total = ask("--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits").splitlines()[0].split(", ")
        pids = [int(x) for x in ask("--query-compute-apps=pid", "--format=csv,noheader").split() if x.isdigit()]
        return dict(name=name.removeprefix("NVIDIA "), load=int(load), used=int(used) / 1024, total=int(total) / 1024, pids=pids)
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def tree(rows: list[dict], root: int) -> set[int]:
    """A process and everything below it."""
    found, new = {root}, {root}
    while new:
        new = {r["i"] for r in rows if r["p"] in new} - found
        found |= new
    return found


def label(row: dict) -> str:
    """A short name for a program: its script if it has one."""
    words = row["c"].replace("\\", "/").replace('"', " ").split()
    script = next((w for w in words[1:] if w.endswith((".py", ".js", ".ps1", ".cmd"))), "")
    folder = next((w.split("/")[-4] for w in words[:1] if "/.venv/Scripts/" in w and w.count("/") > 3), "")
    return " ".join(x for x in (row["n"].removesuffix(".exe"), script.split("/")[-1], f"({folder})" if folder else "") if x)


def usage(before: list[dict], after: list[dict], seconds: float) -> dict[int, float]:
    """Processor threads each process kept busy. A new process with an old number counts as idle."""
    was = {(r["i"], r["n"]): r["t"] or 0. for r in before}
    return {r["i"]: max(0., (r["t"] or 0.) - was.get((r["i"], r["n"]), r["t"] or 0.)) / seconds for r in after}


def others(rows: list[dict], used: dict[int, float], ours: set[int], on_card: set[int]) -> list[str]:
    """Programs outside the queue that do real work: a whole thread or more, or Python on the graphics card."""
    found = set()
    for r in rows:
        name = r["n"].removesuffix(".exe").lower()
        if r["i"] not in ours and name not in CHORES and (used[r["i"]] >= CORES or r["i"] in on_card and name.startswith("python")):
            found.add(label(r))
    return sorted(found)


# Claude and Codex limits. Their own programs are asked, with the accounts they are signed in to on this computer. Neither asks a model.

def claude_limits(answer: dict) -> list[dict]:
    """From what ``/usage`` prints, such as "Current session: 20% used · 1h 19m of 5h · resets Dec 27, 2:30pm (America/New_York)"."""
    if answer.get("num_turns") or answer.get("total_cost_usd"):
        raise RuntimeError("Claude answered /usage with a model, so the queue stopped asking.")
    found = re.findall(r"^Current (session|week \(all models\)): (\d+)% used(?:.*resets ([^(\n]+))?", answer.get("result") or "", re.M)
    if not found:
        raise ValueError("Claude on the PC gave no limits. Check that it is signed in.")
    return [dict(name="5-hour" if which == "session" else "Weekly", used=int(used), resets=resets.strip()) for which, used, resets in found]


def codex_limits(answer: dict) -> list[dict]:
    limits, names = answer["rateLimits"], {300: "5-hour", 10080: "Weekly"}
    found = [dict(name=names[w["windowDurationMins"]], used=w["usedPercent"], resets=clock(w["resetsAt"]) if w.get("resetsAt") else "")
             for w in (limits.get("primary"), limits.get("secondary")) if w and w.get("windowDurationMins") in names]
    if not found:
        raise ValueError(f"Codex on the PC is signed in to an account without 5-hour and weekly limits ({limits.get('planType') or 'unknown'} plan). Sign in to the right one in the Codex app there.")
    return found


def clock(seconds: float) -> str:
    """Written the way Claude does."""
    at = datetime.fromtimestamp(seconds)
    return f"{at:%b} {at.day}, {at.hour % 12 or 12}{f':{at:%M}' if at.minute else ''}{'am' if at.hour < 12 else 'pm'}"


def ask_claude() -> list[dict]:
    program = shutil.which("claude") or str(Path.home() / ".local" / "bin" / "claude.exe")
    out = subprocess.run([program, "-p", "/usage", "--safe-mode", "--no-session-persistence", "--output-format", "json"], capture_output=True, text=True,
                         encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL, timeout=60, cwd=QUEUE, **HIDDEN).stdout
    return claude_limits(json.loads(out))


def ask_codex() -> list[dict]:
    folder = powershell("(Get-AppxPackage OpenAI.Codex).InstallLocation").strip()
    with subprocess.Popen([str(Path(folder, "app", "resources", "codex.exe")), "app-server"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, text=True, encoding="utf-8", cwd=QUEUE, **HIDDEN) as server:
        limit = Timer(40, server.kill)
        limit.start()

        def say(**message) -> None:
            server.stdin.write(json.dumps(message) + "\n")
            server.stdin.flush()

        try:
            say(id=1, method="initialize", params=dict(clientInfo=dict(name="pc_queue", title="PC queue", version="1")))
            for line in server.stdout:
                message = json.loads(line)
                if message.get("id") == 1:
                    say(method="initialized")
                    say(id=2, method="account/rateLimits/read")
                elif message.get("id") == 2:
                    if "result" not in message:
                        break
                    return codex_limits(message["result"])
            raise ValueError("Codex on the PC gave no limits. Check that it is signed in.")
        finally:
            limit.cancel()
            server.kill()


def look_at_limits(askers: dict) -> None:
    """Ask each program once. When one fails, its last numbers stay, with their time."""
    usage = read("usage.json", {})
    for name, ask in list(askers.items()):
        try:
            usage[name] = dict(limits=ask(), at=now(), problem="")
        except Exception as error:  # Whatever goes wrong here must not matter to the jobs.
            known = isinstance(error, (RuntimeError, ValueError)) and not isinstance(error, json.JSONDecodeError)
            usage[name] = dict(limits=[], at="") | usage.get(name, {}) | dict(problem=str(error) if known else f"{name} on the PC did not answer.")
            if isinstance(error, RuntimeError):
                del askers[name]
    write("usage.json", usage)


def watch_limits() -> None:
    askers = dict(Claude=ask_claude, Codex=ask_codex)
    while True:
        try:
            look_at_limits(askers)
        except OSError:
            pass
        sleep(ASK)


# The runner

def stop(job: subprocess.Popen) -> None:
    subprocess.run(["taskkill", "/PID", str(job.pid), "/T", "/F"], capture_output=True, **HIDDEN)
    job.wait(60)


def launch(entry: dict) -> subprocess.Popen:
    # Through cmd, which looks for the program in the job's own folder. A command that cannot start only ends with an error.
    env = {k: v for k, v in os.environ.items() if k != "__PYVENV_LAUNCHER__"}
    with (QUEUE / f"{entry['name']}.log").open("ab") as log:
        return subprocess.Popen(f'cmd /d /s /c "{entry["command"]}"', cwd=entry.get("folder") or ROOT, env=env, stdout=log, stderr=log,
                                stdin=subprocess.DEVNULL, **HIDDEN)


def run() -> None:
    with only_one("lock", wait=False):
        Thread(target=serve, daemon=True).start()
        Thread(target=watch_limits, daemon=True).start()
        loop()


def loop() -> None:
    running: dict[str, subprocess.Popen] = {}
    looks, clear = 0, monotonic() - max(0, QUIET - 60)  # At the start one quiet minute is enough.
    rows, at = programs(), monotonic()
    while True:
        sleep(EVERY)
        fresh = programs()
        passed = monotonic() - at
        used, card = usage(rows, fresh, passed), graphics()
        rows, at = fresh, monotonic()
        busy = others(rows, used, tree(rows, os.getpid()), set(card["pids"]) if card else set())
        looks = looks + 1 if busy else 0
        if busy:
            clear = monotonic()
        held = (QUEUE / "hold").exists()
        if not busy and (QUEUE / "now").exists():  # Someone asked not to wait for the quiet minutes. Other work still goes first.
            clear = monotonic() - QUIET
            (QUEUE / "now").unlink(missing_ok=True)
        rest = max(0, QUIET - (monotonic() - clear))
        load = {name: sum(used.get(i, 0) for i in tree(rows, job.pid)) for name, job in running.items()}
        with editing() as jobs:
            for job in jobs:
                if job["name"] in running:
                    job["spent"] = job.get("spent", 0) + passed
            for name in [n for n, job in running.items() if job.poll() is not None]:
                entry = next((j for j in jobs if j["name"] == name), dict(name=name))
                write("done.json", read("done.json", [])[-49:] + [entry | dict(code=running.pop(name).returncode, at=now())])
                jobs[:] = [j for j in jobs if j["name"] != name]
            wanted, why = plan(jobs, set(running), room())
            keeps = {j["name"] for j in jobs if not j.get("pauses", True)}
            for name in list(running):
                if name not in keeps and (held or looks >= LOOKS or name not in wanted):
                    stop(running.pop(name))
            if not held and not busy and not rest:
                for job in jobs:
                    if job.get("restart") and job["name"] in running:  # Only now, when it can start again at once.
                        stop(running.pop(job["name"]))
                    if job["name"] in wanted and job["name"] not in running:
                        job.pop("restart", None)
                        job.pop("urgent", None)
                        running[job["name"]] = launch(job)
        state = "hold" if held else "busy" if busy else "quiet" if rest and jobs else "ok"
        taken, total = memory()
        write("status.json", dict(at=now(), every=EVERY, running=list(running), state=state, other=busy, rest=round(rest), why=why, load=load, have=room(),
                                  threads=os.cpu_count(), cpu=min(os.cpu_count() or 1, sum(v for i, v in used.items() if i)), ram=[taken, total], gpu=card))


# What people see and do

def is_alive(status: dict) -> bool:
    return bool(status) and (datetime.now() - datetime.strptime(status["at"], "%Y-%m-%d %H:%M")).total_seconds() < 180


def snapshot() -> dict:
    """Everything the page and ``show`` need. Running jobs come first, then the others in the order they have priority."""
    status = read("status.json", {})
    alive = is_alive(status)
    have = status.get("have") or dict(cpu=1, ram=1, gpu=1)
    jobs = [job | dict(needs=needs(job, have), whole=not job.get("cpu"), running=alive and job["name"] in status.get("running", []),
                       why=status.get("why", {}).get(job["name"], "")) for job in read("jobs.json", [])]
    running = {j["name"] for j in jobs if j["running"]}
    for job in jobs:
        if not job["running"]:
            wanted = plan([job | dict(urgent=True), *(j for j in jobs if j is not job)], running, have)[0]
            job["first"] = dict(starts=job["name"] in wanted, stops=[j["name"] for j in jobs if j["running"] and j["name"] not in wanted])
    jobs.sort(key=lambda j: not j["running"])
    held = (QUEUE / "hold").exists()
    return dict(alive=alive, held=held, soon=(QUEUE / "now").exists(), status=status, disk=storage(), usage=read("usage.json", {}), jobs=jobs, done=read("done.json", [])[::-1][:20], cleared=len(read("cleared.json", [])))


def move(jobs: list[dict], name: str, step: int, running: set[str], have: dict) -> None:
    """Swap a waiting job with the next waiting one, without pausing a running job for it."""
    spots = [i for i, j in enumerate(jobs) if j["name"] not in running]
    here = next((k for k, i in enumerate(spots) if jobs[i]["name"] == name), None)
    if here is None or not 0 <= here + step < len(spots):
        return
    a, b = sorted((spots[here], spots[here + step]))
    jobs[a], jobs[b] = jobs[b], jobs[a]
    wanted = plan(jobs, running, have)[0]
    kept = [j for j in jobs if j["name"] in running and j["name"] not in wanted]
    if kept:
        rest = [j for j in jobs if j not in kept]
        at = rest.index(jobs[a])
        jobs[:] = [*rest[:at], *kept, *rest[at:]]


def change(action: str, name: str = "") -> None:
    """What the page's buttons do."""
    if action == "hold":
        QUEUE.mkdir(parents=True, exist_ok=True)
        (QUEUE / "hold").touch()
        (QUEUE / "now").unlink(missing_ok=True)
    elif action == "now":
        QUEUE.mkdir(parents=True, exist_ok=True)
        (QUEUE / "now").touch()
    elif action == "go":
        (QUEUE / "hold").unlink(missing_ok=True)
    elif action in ("up", "down", "first", "drop", "restart", "clear", "undo"):
        with editing() as jobs:
            status = read("status.json", {})
            running = status.get("running", [])
            at = next((i for i, j in enumerate(jobs) if j["name"] == name), None)
            if action == "undo":
                jobs += [j for j in read("cleared.json", []) if all(j["name"] != k["name"] for k in jobs)]
                write("cleared.json", [])
            elif action == "clear" or action == "drop" and at is not None:
                gone = [j for j in jobs if j["name"] not in running and (action == "clear" or j["name"] == name)]
                if action == "drop" and not gone:
                    raise SystemExit("it is running; pause the queue first")
                if gone:
                    write("cleared.json", gone)
                jobs[:] = [j for j in jobs if j not in gone]
            elif action == "restart":
                if at is None:
                    raise SystemExit(f"no job called {name}")
                if not is_alive(status) or name not in running:
                    raise SystemExit(f"{name} is not running; it uses the newest files when it starts")
                if not jobs[at].get("pauses", True):
                    raise SystemExit(f"{name} was added as a job that cannot pause, so a restart would lose its work")
                jobs[at]["restart"] = True
            elif action == "first" and at is not None:
                jobs.insert(0, jobs.pop(at) | dict(urgent=True))
            elif action in ("up", "down"):
                move(jobs, name, 1 if action == "down" else -1, set(running) if is_alive(status) else set(), status.get("have") or room())
    else:
        raise SystemExit(f"unknown action {action}")


def tail(name: str, size: int = 6000) -> str:
    path = QUEUE / f"{name}.log"
    if not re.fullmatch(r"[\w.-]+", name) or not path.exists():
        return ""
    with path.open("rb") as file:
        file.seek(max(0, path.stat().st_size - size))
        return file.read().decode("utf-8", "replace")


class Page(BaseHTTPRequestHandler):
    """Only for this computer, and for the addresses in runs/queue/hosts.json, under which Tailscale shares it with the owner's other
    devices (``tailscale serve --bg --http=80 8799``). Another website in the browser can neither read it nor press its buttons."""

    def answer(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        for key, value in {"Content-Type": f"{kind}; charset=utf-8", "Content-Length": len(body), "Cache-Control": "no-store",
                           "X-Frame-Options": "DENY", "X-Content-Type-Options": "nosniff"}.items():
            self.send_header(key, str(value))
        self.end_headers()
        self.wfile.write(body)

    def known(self) -> bool:
        port = self.server.server_address[1]
        if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}", *read("hosts.json", [])):
            return True
        self.answer(403, b"", "text/plain")
        return False

    def do_GET(self) -> None:
        if not self.known():
            return
        url = urlsplit(self.path)
        if url.path == "/":
            self.answer(200, Path(__file__).with_name("pc_queue.html").read_bytes(), "text/html")
        elif url.path == "/state":
            self.answer(200, json.dumps(snapshot()).encode(), "application/json")
        elif url.path == "/log":
            self.answer(200, tail(parse_qs(url.query).get("name", [""])[0]).encode(), "text/plain")
        else:
            self.answer(404, b"", "text/plain")

    def do_POST(self) -> None:
        if not self.known():
            return
        if self.headers.get("X-Queue") != "1":  # A form on another site cannot send it.
            return self.answer(403, b"", "text/plain")
        try:
            asked = json.loads(self.rfile.read(min(10_000, int(self.headers.get("Content-Length") or 0))))
            change(str(asked["action"]), str(asked.get("name", "")))
            self.answer(200, json.dumps(snapshot()).encode(), "application/json")
        except (ValueError, KeyError, SystemExit) as error:
            self.answer(400, str(error).encode(), "text/plain")

    def log_message(self, *args) -> None:
        pass


def serve() -> None:
    ThreadingHTTPServer(("127.0.0.1", PORT), Page).serve_forever()


def app(over_ssh: bool) -> None:
    """The page in its own window. From the laptop it comes through SSH, so nothing is open to the network."""
    line = subprocess.Popen(["ssh", "-N", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=20",
                             "-L", f"{PORT}:127.0.0.1:{PORT}", "pc"]) if over_ssh else None
    sleep(3 if line else 0)
    address = f"http://localhost:{PORT}/"
    if line and line.poll() is not None:
        print("Another window already has the connection, or the PC did not answer.")
    edge = shutil.which("msedge") or next((p for v in ("ProgramFiles(x86)", "ProgramFiles") if os.environ.get(v)
                                           and (p := Path(os.environ[v], "Microsoft/Edge/Application/msedge.exe")).exists()), None)
    if edge:
        subprocess.Popen([str(edge), f"--app={address}", "--window-size=1180,860"])
    else:
        import webbrowser
        webbrowser.open(address)
    if line and line.poll() is None:
        print("The queue is open. Close this window to disconnect.")
        line.wait()


def show() -> None:
    s = snapshot()
    status = s["status"]
    print(f"Queue at {now()}" + ("" if s["alive"] else ": THE RUNNER IS NOT RUNNING (start it with: start)"))
    if s["alive"] and not s["held"] and any(j["running"] for j in s["jobs"]):  # Other work that was too short to pause them changes the state too.
        waits = status["state"] != "ok" and not all(j["running"] for j in s["jobs"])
        print("  running" + (", the waiting jobs need the PC to be quiet for a while first" if waits else ""))
    elif s["alive"] and s["jobs"]:
        print({"hold": "  paused by hand, until: go", "busy": f"  paused, other work: {', '.join(status['other'])}",
               "quiet": "  starting in a moment" if s["soon"] else f"  paused, waiting for {status['rest'] / 60:.0f} more quiet minutes", "ok": "  running"}["hold" if s["held"] else status["state"]])
    print(f"  {s['disk']['free']:.0f} of {s['disk']['total']:.0f} GB free on {s['disk']['drive']}")
    for name, use in s["usage"].items():
        print(f"  {name}: " + "; ".join([*(f"{x['name']} {x['used']}% used, resets {x['resets'] or 'unknown'}" for x in use["limits"]), *filter(None, [use["problem"]])])
              + (f" (at {use['at']})" if use["at"] else ""))
    for i, job in enumerate(s["jobs"], 1):
        n, left = job["needs"], job.get("hours", 0) - job.get("spent", 0) / 3600
        want = "whole PC" if job["whole"] else f"{n['cpu']} threads, {n['ram']} GB" + (", GPU" if n["gpu"] else "")
        print(f"  {i}. {'waiting' if not job['running'] else 'RESTARTING' if job.get('restart') else 'RUNNING'}  {job['name']}  [{want}]  "
              + (f"about {max(left, .1):.1f} h left  " if job.get("hours") else "") + job["note"])
    if not s["jobs"]:
        print("  no jobs")
    for job in s["done"][:3]:
        print(f"  finished {job['at']}  {job['name']}  exit code {job['code']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pc", action="store_true", help="act on the PC, over SSH")
    parser.add_argument("do", choices=("app", "show", "add", "set", "drop", "restart", "hold", "go", "now", "start", "run"))
    parser.add_argument("name", nargs="?")
    parser.add_argument("command", nargs="?")
    parser.add_argument("--note", help="what it is, in plain words")
    parser.add_argument("--cpu", type=int, help="processor threads it uses; without this it gets the whole PC")
    parser.add_argument("--ram", type=int, help="GB of memory it uses at most (4 if not given)")
    parser.add_argument("--gpu", action="store_true", default=None, help="it uses the graphics card")
    parser.add_argument("--hours", type=float, help="how long it takes in all")
    parser.add_argument("--done", type=float, help="hours of those that are done already")
    parser.add_argument("--folder", help="where the command runs, if not in this project")
    parser.add_argument("--no-pause", action="store_true", help="for a job that cannot resume")
    parser.add_argument("--first", action="store_true")
    args = parser.parse_args()
    if args.do == "app":
        return app(args.pc)
    if args.pc:
        # Encoded, so that no shell on the way changes the quotes of a command.
        words = [a for a in sys.argv[1:] if a != "--pc"]
        quoted = " ".join("'" + w.replace("'", "''").replace('"', '\\"') + "'" for w in words)
        script = ("$ProgressPreference='SilentlyContinue'; Set-Location $HOME\\Downloads\\GitHub\\catan-ai; "
                  f"& .venv\\Scripts\\python.exe tools\\pc_queue.py {quoted}; exit $LASTEXITCODE")
        encoded = base64.b64encode(script.encode("utf-16-le")).decode()
        sys.exit(subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "pc", f"powershell -NoProfile -EncodedCommand {encoded}"],
                                timeout=90).returncode)
    given = {k: v for k, v in dict(note=args.note, cpu=args.cpu, ram=args.ram, gpu=args.gpu, hours=args.hours, folder=args.folder,
                                   spent=args.done and args.done * 3600).items() if v is not None}
    if args.folder and not Path(args.folder).is_dir():
        raise SystemExit(f"no such folder on this computer: {args.folder}")
    if args.do == "run":
        run()
    elif args.do == "start":
        # Through WMI, so that it outlives the SSH session. A second runner stops by itself.
        line = f'"{sys.executable}" "{Path(__file__).resolve()}" run'
        powershell("Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments "
                   f"@{{CommandLine='{line}'; CurrentDirectory='{ROOT}'}} | Out-Null")
        sleep(EVERY + 12)
    elif args.do == "add":
        if not args.command or not re.fullmatch(r"[\w.-]+", args.name or ""):
            raise SystemExit("add needs a NAME of letters, digits, - and _, and a COMMAND")
        with editing() as jobs:
            if any(j["name"] == args.name for j in jobs):
                raise SystemExit(f"there is already a job called {args.name}")
            jobs.insert(0 if args.first else len(jobs), dict(name=args.name, command=args.command, note="", pauses=not args.no_pause, added=now())
                        | (dict(urgent=True) if args.first else {}) | given)
    elif args.do == "set":
        with editing() as jobs:
            job = next((j for j in jobs if j["name"] == args.name), None)
            if not job:
                raise SystemExit(f"no job called {args.name}")
            job.update(given)
    elif args.do != "show":
        change(args.do, args.name or "")
    show()


if __name__ == "__main__":
    main()
