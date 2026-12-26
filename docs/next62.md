# Task 62 — Prepare the next PC run

Task 62 produced the [task 63 brief](../tasks/63_draft_winners.md), [opening model](../catan/rl/next63.py) and [resumable runner](../tools/next63.py). The model learns from the winners of trading v11a-both games. It evaluates the public board after setup, before the first roll, and helps choose the two starting settlements. Fresh matches decide whether the experiment advances.

## Run and resume

After the current PC job and any release gate finish, Claude can start or resume from the repository root with the same command.

```powershell
.venv\Scripts\python.exe -u -m tools.next63 --workers 28
```

Allow **1 GiB of disk and an estimated 4–17 hours**. The run needs the existing native library and v11a-both checkpoint. The screen stops the run below 612/2,400 wins or after 5 h 50 min. The deciding match rotates one candidate against three v11a-both with player trades across 2,400 boards from seed 2,700,000,000,000. It needs at least 2,496/9,600 wins and both 95% lower bounds above 25%. The overall cutoff is 23 h 45 min including downtime.

Read `runs/next63/run/summary.json`. A pass recommends a separate release gate. Nothing is installed automatically. The [experiment notes](next63.md) cover input checks, saved models and the gate adapter still needed if it passes.

## Local verification

```powershell
.venv\Scripts\python.exe -m pytest -q tests/next62
.venv\Scripts\python.exe -m pytest -q tests/next63
.venv\Scripts\python.exe -m tools.next63 --smoke --workers 1
```

The task 62 tests use synthetic outcomes to check the handoff between stages. The task 63 tests cover the model, game loop and recovery. Under load on the laptop, smoke took 16.43 seconds and the repeat took 2.15 seconds with all ten saved files unchanged. Smoke uses heuristic stand-ins outside the candidate's draft and cannot qualify. PC throughput, full-scale training, strength and serving latency remain unverified.
