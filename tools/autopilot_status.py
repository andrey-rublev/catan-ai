"""One compact status report for the autopilot, so each wake-up costs few tokens.

Usage: python tools/autopilot_status.py
"""
from __future__ import annotations

import csv
import io
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(args: list[str], timeout: int = 60) -> str:
    try:
        out = subprocess.run(args, cwd=ROOT, capture_output=True, timeout=timeout)
        return (out.stdout + out.stderr).decode("utf-8", "replace").replace("\x00", "").strip()
    except Exception as exc:  # noqa: BLE001
        return f"ERROR {type(exc).__name__}: {exc}"


def section(title: str, body: str) -> None:
    print(f"== {title}\n{body}\n")


section("codex usage", run(["python", "tools/astra.py", "status"]))

# Astra agents running on this laptop (detached launches write logs/agents/<name>.status.log).
procs = run(["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'astra.py run' } | "
             "ForEach-Object { $_.CommandLine }"])
lines = []
for log in sorted((ROOT / "logs" / "agents").glob("*.status.log"), key=lambda p: p.stat().st_mtime)[-4:]:
    tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-2:]
    lines.append(f"{log.stem}: " + " | ".join(tail))
section("astra agents", (procs or "none running") + "\n" + "\n".join(lines))

# Heavy PC jobs wait in line there, and pause while the user needs the PC.
section("pc queue", run(["python", "tools/pc_queue.py", "--pc", "show"], timeout=95))

# What the PC is doing now: this project's processes, the newest files in runs, and the last log lines.
section("pc now", run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "pc",
                       "cd $HOME\\Downloads\\GitHub\\catan-ai; Get-Date -Format 'yyyy-MM-dd HH:mm'; "
                       "Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python|^cmd' -and "
                       "$_.CommandLine -match 'hard_values|more_values|catan' } | "
                       "ForEach-Object { $_.CommandLine.Trim() } | Sort-Object -Unique; "
                       "$f = Get-ChildItem runs -File -Recurse -Depth 1 -Include *.log,*.json,*.txt | "
                       "Sort-Object LastWriteTime -Descending; "
                       "$f | Select-Object -First 5 | ForEach-Object { \"$($_.LastWriteTime.ToString('MM-dd HH:mm')) $($_.FullName)\" }; "
                       "$l = $f | Where-Object { $_.Extension -eq '.log' -and $_.Length } | Select-Object -First 1; "
                       "\"-- $($l.Name)\"; Get-Content $l.FullName -Tail 4"], timeout=90))

# Generation training on the PC: newest run folder with a generations.csv.
pc = run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "pc",
          "cd $HOME\\Downloads\\GitHub\\catan-ai; "
          "$r = Get-ChildItem runs -Directory | Where-Object { Test-Path \"$($_.FullName)\\generations.csv\" } | "
          "Sort-Object LastWriteTime | Select-Object -Last 1; "
          "\"RUN=$($r.Name)\"; Get-Content \"$($r.FullName)\\train.log\" -Tail 3; "
          "\"CSV_BEGIN\"; Get-Content \"$($r.FullName)\\generations.csv\"; \"CSV_END\"; "
          "if (Test-Path \"$($r.FullName)\\summary.json\") { \"SUMMARY=yes\" }; "
          "\"PY=\" + (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'train_v|catan\\.rl\\.v[0-9]' }).Count; "
          "\"GPU=\" + (nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader)"], timeout=90)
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
