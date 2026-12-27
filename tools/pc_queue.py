"""A queue for heavy jobs on the training PC that stays out of the way of everything else running there.

Jobs run one at a time, and only while nobody else is using the PC. When another program starts real work, the running job is
stopped at once and goes back to the front. **So a queued job must resume from its own files.** One that cannot needs --no-pause:
it still waits for its turn, but then runs to the end. Any project can use the queue, not only this one.

    python tools/pc_queue.py --pc show                                 # from the laptop: what runs and what waits
    python tools/pc_queue.py --pc add NAME "COMMAND" --note "..."      # at the end; --first pauses the running job
    python tools/pc_queue.py --pc add NAME "COMMAND" --folder "C:\\path\\to\\another\\project"
    python tools/pc_queue.py --pc drop NAME                            # a waiting job
    python tools/pc_queue.py --pc hold                                 # pause everything until "go"
    python tools/pc_queue.py --pc go
    python tools/pc_queue.py --pc start                                # start the runner, after a reboot for example

Without ``--pc`` the same commands act on this computer. State is in ``runs/queue/``. A job's output goes to ``runs/queue/NAME.log``.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "runs" / "queue"
EVERY = 15  # seconds between looks
CORES = 1.  # processor cores that one other program must use to count as real work
LOOKS = 2  # busy looks in a row before a job is paused
QUIET = 600  # seconds without other work before a job starts or goes on
# Windows' own chores, which come and go by themselves.
CHORES = {"idle", "system", "registry", "memory compression", "msmpeng", "tiworker", "trustedinstaller", "searchindexer", "dwm", "wmiprvse",
          "compattelrunner", "svchost", "nvidia-smi", "powershell", "sshd", "csrss", "mousocoreworker"}
LIST = """$c=@{}; Get-Process | % { $c[$_.Id]=$_.CPU }
Get-CimInstance Win32_Process | % { [pscustomobject]@{i=$_.ProcessId;p=$_.ParentProcessId;n=$_.Name;t=[double]$c[[int]$_.ProcessId];c="$($_.CommandLine)"} } |
ConvertTo-Json -Compress"""


def powershell(script: str) -> str:
    return subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=60, creationflags=subprocess.CREATE_NO_WINDOW).stdout


def read(name: str, default):
    path = QUEUE / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write(name: str, value) -> None:
    QUEUE.mkdir(parents=True, exist_ok=True)
    part = QUEUE / (name + ".part")
    part.write_text(json.dumps(value, indent=1), encoding="utf-8")
    part.replace(QUEUE / name)


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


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


def others(before: list[dict], after: list[dict], seconds: float, ours: set[int], graphics: set[int]) -> list[str]:
    """Programs outside our own that do real work: a core or more, or Python on the graphics card."""
    was = {(r["i"], r["n"]): r["t"] or 0. for r in before}
    found = set()
    for r in after:
        name = r["n"].removesuffix(".exe").lower()
        if r["i"] in ours or name in CHORES:
            continue
        cores = ((r["t"] or 0.) - was.get((r["i"], r["n"]), r["t"] or 0.)) / seconds
        if cores >= CORES or r["i"] in graphics and name.startswith("python"):
            found.add(label(r))
    return sorted(found)


def on_graphics() -> set[int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True, timeout=30,
                             creationflags=subprocess.CREATE_NO_WINDOW).stdout
    except OSError:
        return set()
    return {int(x) for x in out.split() if x.isdigit()}


def stop(job: subprocess.Popen) -> None:
    subprocess.run(["taskkill", "/PID", str(job.pid), "/T", "/F"], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
    job.wait(60)


def launch(entry: dict) -> subprocess.Popen:
    # Through cmd, which looks for the program in the job's own folder. A command that cannot start only ends with an error.
    env = {k: v for k, v in os.environ.items() if k != "__PYVENV_LAUNCHER__"}
    with (QUEUE / f"{entry['name']}.log").open("ab") as log:
        return subprocess.Popen(f'cmd /d /s /c "{entry["command"]}"', cwd=entry.get("folder") or ROOT, env=env, stdout=log, stderr=log,
                                stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)


def run() -> None:
    """The loop on the PC. Whoever holds the lock file open is the one runner."""
    import msvcrt

    QUEUE.mkdir(parents=True, exist_ok=True)
    lock = (QUEUE / "lock").open("a+")
    try:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        raise SystemExit("the queue is already running")
    job, name, pauses, looks, clear = None, "", True, 0, monotonic() - max(0, QUIET - 60)  # At the start one quiet minute is enough.
    rows, at = json.loads(powershell(LIST)), monotonic()
    while True:
        sleep(EVERY)
        try:
            fresh = json.loads(powershell(LIST))
        except (ValueError, subprocess.TimeoutExpired):
            continue
        ours = tree(fresh, os.getpid())
        busy = others(rows, fresh, monotonic() - at, ours, on_graphics())
        rows, at = fresh, monotonic()
        looks = looks + 1 if busy else 0
        if busy:
            clear = monotonic()
        held = (QUEUE / "hold").exists()
        if job and job.poll() is not None:
            write("done.json", read("done.json", []) + [dict(name=name, code=job.returncode, at=now())])
            write("jobs.json", [j for j in read("jobs.json", []) if j["name"] != name])
            job = None
        waiting = read("jobs.json", [])
        if job and pauses and (held or looks >= LOOKS or waiting and waiting[0]["name"] != name):
            stop(job)
            job = None
        rest = max(0, QUIET - (monotonic() - clear))
        if not job and waiting and not held and not busy and not rest:
            name, pauses = waiting[0]["name"], waiting[0].get("pauses", True)
            job = launch(waiting[0])
        why = ("" if job else "on hold" if held else f"other work: {', '.join(busy)}" if busy else
               f"waiting for {rest / 60:.0f} more quiet minutes" if rest else "nothing to do")
        write("status.json", dict(at=now(), running=name if job else None, why=why))


def show() -> None:
    status, jobs = read("status.json", {}), read("jobs.json", [])
    alive = status and (datetime.now() - datetime.strptime(status["at"], "%Y-%m-%d %H:%M")).total_seconds() < 180
    print(f"Queue at {now()}" + ("" if alive else ": THE RUNNER IS NOT RUNNING (start it with: start)"))
    if alive and status["why"]:
        print("  paused, " + status["why"] if jobs else "  " + status["why"])
    for i, job in enumerate(jobs, 1):
        state = "RUNNING" if alive and job["name"] == status["running"] else "waiting"
        print(f"  {i}. {state}  {job['name']}  {job['note']}")
    for job in read("done.json", [])[-3:]:
        print(f"  finished {job['at']}  {job['name']}  exit code {job['code']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pc", action="store_true", help="act on the PC, over SSH")
    parser.add_argument("do", choices=("show", "add", "drop", "hold", "go", "start", "run"))
    parser.add_argument("name", nargs="?")
    parser.add_argument("command", nargs="?")
    parser.add_argument("--note", default="")
    parser.add_argument("--first", action="store_true")
    parser.add_argument("--folder", default="", help="where the command runs, if not in this project")
    parser.add_argument("--no-pause", action="store_true", help="for a job that cannot resume")
    args = parser.parse_args()
    if args.pc:
        # Encoded, so that no shell on the way changes the quotes of a command.
        words = [a for a in sys.argv[1:] if a != "--pc"]
        quoted = " ".join("'" + w.replace("'", "''").replace('"', '\\"') + "'" for w in words)
        script = ("$ProgressPreference='SilentlyContinue'; Set-Location $HOME\\Downloads\\GitHub\\catan-ai; "
                  f"& .venv\\Scripts\\python.exe tools\\pc_queue.py {quoted}; exit $LASTEXITCODE")
        encoded = base64.b64encode(script.encode("utf-16-le")).decode()
        sys.exit(subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "pc", f"powershell -NoProfile -EncodedCommand {encoded}"],
                                timeout=90).returncode)
    jobs = read("jobs.json", [])
    if args.do == "run":
        run()
    elif args.do == "start":
        # Through WMI, so that it outlives the SSH session. A second runner stops by itself.
        line = f'"{sys.executable}" "{Path(__file__).resolve()}" run'
        powershell("Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments "
                   f"@{{CommandLine='{line}'; CurrentDirectory='{ROOT}'}} | Out-Null")
        sleep(EVERY + 10)
    elif args.do == "add":
        if not args.name or not args.command or any(j["name"] == args.name for j in jobs):
            raise SystemExit("add needs a new NAME and a COMMAND")
        if args.folder and not Path(args.folder).is_dir():
            raise SystemExit(f"no such folder on this computer: {args.folder}")
        entry = dict(name=args.name, command=args.command, note=args.note, folder=args.folder, pauses=not args.no_pause, added=now())
        write("jobs.json", [entry, *jobs] if args.first else [*jobs, entry])
    elif args.do == "drop":
        if read("status.json", {}).get("running") == args.name:
            raise SystemExit("it is running; hold the queue first")
        write("jobs.json", [j for j in jobs if j["name"] != args.name])
    elif args.do == "hold":
        QUEUE.mkdir(parents=True, exist_ok=True)
        (QUEUE / "hold").touch()
    elif args.do == "go":
        (QUEUE / "hold").unlink(missing_ok=True)
    show()


if __name__ == "__main__":
    main()
