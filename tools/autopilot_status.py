"""One compact status report for the autopilot, so each wake-up costs few tokens.

Usage: python tools/autopilot_status.py
"""
from __future__ import annotations

import csv
import io
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ON_PC = (ROOT / "runs" / "queue" / "done.json").exists()  # the queue lives there; else this is the laptop, which reaches the PC over SSH


def run(args: list[str], timeout: int = 60) -> str:
    try:
        out = subprocess.run(args, cwd=ROOT, capture_output=True, timeout=timeout)
        return (out.stdout + out.stderr).decode("utf-8", "replace").replace("\x00", "").strip()
    except Exception as exc:  # noqa: BLE001
        return f"ERROR {type(exc).__name__}: {exc}"


def on_pc(script: str) -> str:
    shell = ["powershell", "-NoProfile", "-Command"] if ON_PC else ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "pc"]
    return run([*shell, "cd $HOME\\Downloads\\GitHub\\catan-ai; " + script], timeout=90)


def section(title: str, body: str) -> None:
    print(f"== {title}\n{body}\n")


section("codex usage", run(["python", "tools/astra.py", "status"]))

# Astra agents running on this computer (detached launches write logs/agents/<name>.status.log).
procs = run(["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'astra.py run' -and $_.Name -like 'python*' } | "
             "ForEach-Object { $_.CommandLine }"])
lines = []
for log in sorted((ROOT / "logs" / "agents").glob("*.status.log"), key=lambda p: p.stat().st_mtime)[-4:]:
    tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-2:]
    lines.append(f"{log.stem}: " + " | ".join(tail))
section("astra agents", (procs or "none running") + "\n" + "\n".join(lines))

# Heavy PC jobs wait in line there, and pause while the user needs the PC. After it, how this project's newest jobs ended or how far they are.
section("pc queue", run(["python", "tools/pc_queue.py", *([] if ON_PC else ["--pc"]), "show"], timeout=90))
section("pc logs", on_pc("Get-Date -Format 'yyyy-MM-dd HH:mm'; "
                         "Get-ChildItem runs\\queue -Filter *.log | Where-Object { $_.Name -match '^(catan|rl_)' } | "
                         "Sort-Object LastWriteTime -Descending | Select-Object -First 3 | ForEach-Object { "
                         "\"-- $($_.Name) $($_.LastWriteTime.ToString('MM-dd HH:mm'))\"; Get-Content $_.FullName -Tail 4 }"))

# Generation training on the PC: newest run folder with a generations.csv.
pc = on_pc("$r = Get-ChildItem runs -Directory | Where-Object { Test-Path \"$($_.FullName)\\generations.csv\" } | "
          "Sort-Object LastWriteTime | Select-Object -Last 1; "
          "\"RUN=$($r.Name)\"; Get-Content \"$($r.FullName)\\train.log\" -Tail 3 -ErrorAction SilentlyContinue; "
          "\"CSV_BEGIN\"; Get-Content \"$($r.FullName)\\generations.csv\"; \"CSV_END\"; "
          "if (Test-Path \"$($r.FullName)\\summary.json\") { \"SUMMARY=yes\" }; "
          "\"PY=\" + (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'train_v|catan\\.rl\\.v[0-9]' }).Count; "
          "\"GPU=\" + (nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader)")
if "CSV_BEGIN" in pc:
    head, rest = pc.split("CSV_BEGIN", 1)
    table, tail = rest.split("CSV_END", 1)
    rows = list(csv.DictReader(io.StringIO(table.strip())))
    keep = ("generation", "champion", "pre_wins", "skipped", "raw_rate", "wins", "accepted", "elapsed")
    shown = [" ".join(f"{k}={r.get(k, '')}" for k in keep if k in r) for r in rows[-6:]]
    accepted = sum(r.get("accepted") == "True" for r in rows)
    pc = head.strip() + f"\ngenerations={len(rows)} accepted={accepted}\n" + "\n".join(shown) + "\n" + tail.strip()
section("pc training", pc)

section("git", run(["git", "status", "--short"]) or "clean")
roadmap = (ROOT / "tasks" / "ROADMAP.md").read_text(encoding="utf-8").splitlines()
section("roadmap queue", "\n".join(l for l in roadmap if l.startswith("- [")))
