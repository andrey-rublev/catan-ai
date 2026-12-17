"""Run a task brief through Codex (gpt-6.3-astra), auto-resuming after usage limits reset.

Usage:
  python tools/astra.py run tasks/01_engine.md [--name engine]
  python tools/astra.py status          # current Codex rate-limit windows
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs" / "agents"
CODEX_HOME = Path.home() / ".codex"


def _find_codex() -> str:
    """Prefer the full CLI bundled with the Codex desktop app (it ships the code-mode host).
    WindowsApps can't be listed, so ask Appx for the install location."""
    if os.environ.get("CODEX_BIN"):
        return os.environ["CODEX_BIN"]
    try:
        loc = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-AppxPackage OpenAI.Codex).InstallLocation"],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        if loc and Path(loc[-1], "app", "resources", "codex.exe").exists():
            return str(Path(loc[-1], "app", "resources", "codex.exe"))
    except Exception:
        pass
    return str(CODEX_HOME / ".sandbox-bin" / "codex.exe")


CODEX = _find_codex()
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
MODEL = os.environ.get("ASTRA_MODEL", "gpt-6.3-astra")
LIMIT_PAT = re.compile(r"usage limit|rate limit|too many requests|429|quota|try again", re.I)
MAX_ATTEMPTS = 12

BASE_ARGS = [
    "--json",
    "-m", MODEL,
    "--skip-git-repo-check",
    "-s", "workspace-write",
    "-c", "sandbox_workspace_write.network_access=true",
    "-C", str(ROOT),
]


def log(name: str, msg: str) -> None:
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOGS / f"{name}.status.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def latest_rate_limits() -> dict | None:
    """Newest rate_limits block from Codex session logs."""
    files = sorted(glob.glob(str(CODEX_HOME / "sessions" / "**" / "*.jsonl"), recursive=True),
                   key=os.path.getmtime, reverse=True)[:5]
    for path in files:
        found = None
        with open(path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                if '"rate_limits"' not in line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rl = _find_key(obj, "rate_limits")
                if rl:
                    found = rl
        if found:
            return found
    return None


def _find_key(obj, key):
    if isinstance(obj, dict):
        if key in obj and obj[key]:
            return obj[key]
        for v in obj.values():
            r = _find_key(v, key)
            if r:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find_key(v, key)
            if r:
                return r
    return None


def reset_time() -> float:
    """Epoch seconds when usage is next available (falls back to 30 min from now)."""
    rl = latest_rate_limits() or {}
    exhausted = [w.get("resets_at") for w in (rl.get("primary"), rl.get("secondary"))
                 if w and w.get("used_percent", 0) >= 99 and w.get("resets_at")]
    if exhausted:
        return max(exhausted) + 60
    return time.time() + 15 * 60


def run_codex(name: str, args: list[str], prompt: str) -> tuple[str | None, bool, bool]:
    """Returns (thread_id, completed_ok, hit_limit)."""
    thread_id, ok, limit = None, False, False
    with open(LOGS / f"{name}.jsonl", "a", encoding="utf-8") as out:
        proc = subprocess.Popen([CODEX, "exec", *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        proc.stdin.write(prompt)
        proc.stdin.close()
        for line in proc.stdout:
            out.write(line)
            out.flush()
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                if LIMIT_PAT.search(line) and "error" in line.lower():
                    limit = True
                continue
            t = ev.get("type")
            if t == "thread.started":
                thread_id = ev.get("thread_id")
            elif t == "turn.completed":
                ok = True
                break
            elif t in ("turn.failed", "error"):
                msg = json.dumps(ev)
                log(name, f"codex error: {msg[:300]}")
                if LIMIT_PAT.search(msg):
                    limit = True
                if t == "turn.failed":
                    break
            elif t == "item.completed" and ev.get("item", {}).get("type") == "agent_message":
                (LOGS / f"{name}.last.md").write_text(ev["item"].get("text", ""), encoding="utf-8")
        # Background processes the agent spawned can keep the pipe open after codex exits.
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    return thread_id, ok and not limit, limit


def acceptance(name: str) -> tuple[bool, str]:
    """A task only counts as done if its docs exist and its tests pass."""
    if not (ROOT / "docs" / f"{name}.md").exists():
        return False, f"docs/{name}.md is missing"
    tests = ROOT / "tests" / name
    if not tests.exists():
        return False, f"tests/{name}/ is missing"
    r = subprocess.run([str(VENV_PY), "-m", "pytest", "-q", "-x", str(tests)], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3600)
    tail = (r.stdout + r.stderr)[-3000:]
    return r.returncode == 0, tail


def cmd_run(brief: Path, name: str, resume: str | None = None, message: Path | None = None) -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    thread_id, text = resume, brief.read_text(encoding="utf-8")
    if resume:
        text = "Usage has reset. Re-check the repo state, then continue the original task until it is fully done."
        if message:
            text = message.read_text(encoding="utf-8")
    log(name, f"starting {brief.name} on {MODEL} via {CODEX}")
    for attempt in range(1, MAX_ATTEMPTS + 1):
        args = [*BASE_ARGS, "resume", thread_id, "-"] if thread_id else [*BASE_ARGS, "-"]
        tid, ok, limit = run_codex(name, args, text)
        thread_id = tid or thread_id
        if limit:
            wake = reset_time()
            log(name, f"usage limit hit; sleeping until {datetime.fromtimestamp(wake):%Y-%m-%d %H:%M}")
            while time.time() < wake:
                time.sleep(min(300, max(1, wake - time.time())))
            text = ("You were interrupted by a usage limit. Re-check the repo state, then continue the "
                    "original task until it is fully done.")
            continue
        if not ok:
            log(name, f"codex exited without completing (attempt {attempt}); retrying in 60s")
            time.sleep(60)
            text = "You were interrupted. Re-check the repo state and continue the original task until done."
            if not thread_id:
                text = brief.read_text(encoding="utf-8")
            continue
        passed, detail = acceptance(name)
        if passed:
            log(name, "DONE")
            return 0
        log(name, f"acceptance failed (attempt {attempt}): {detail[-300:]}")
        text = ("The orchestrator's acceptance check failed (it requires docs/" + name + ".md and passing "
                "tests in tests/" + name + "/ run with .venv\\Scripts\\python.exe -m pytest). "
                "Fix this and finish the task. If something outside your control blocks you, explain exactly "
                "what.\n\n" + detail)
    log(name, "FAILED: max attempts reached")
    return 1


def cmd_status() -> int:
    rl = latest_rate_limits()
    if not rl:
        print("no rate-limit info found")
        return 1
    for k in ("primary", "secondary"):
        w = rl.get(k) or {}
        if w:
            when = datetime.fromtimestamp(w["resets_at"]) if w.get("resets_at") else "?"
            print(f"{k:9} {w.get('used_percent')}% used of {w.get('window_minutes')}min window, resets {when}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("brief", type=Path)
    r.add_argument("--name")
    r.add_argument("--resume", help="Codex thread id to continue")
    r.add_argument("--message", type=Path, help="with --resume: file whose text is sent instead of the default")
    sub.add_parser("status")
    a = p.parse_args()
    if a.cmd == "status":
        return cmd_status()
    return cmd_run(a.brief, a.name or a.brief.stem, a.resume, a.message)


if __name__ == "__main__":
    sys.exit(main())
