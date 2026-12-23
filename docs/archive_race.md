# Windows replay archives

Concurrent reads and replacement of the same valid replay failed in both
directions on Windows. A denied read could return 422 or omit a game from
history. A denied save could leave the previous analysis on disk. This
reproduces the race, though the original release runs had no error trace
identifying the exact file operation.

One writer and three readers used a single replay in a temporary directory.
Observed failure counts vary with scheduling.

| Operation | Attempts | Before | After |
| --- | ---: | ---: | ---: |
| Save (PermissionError) | 500 | 166 | 0 |
| Missing from archives | 500 | 32 | 0 |
| Replay GET | 100 | 3 | 0 |
| Export GET | 100 | 21 | 0 |

A process-wide lock covers each byte read or atomic replacement. Workers
retry PermissionError after 10, 20 and 40 ms outside the lock. Validation
and analysis stay outside it too. Export sends the validated bytes directly,
so there is no later file open. The existing finish workers needed no changes.

Run `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/archive_race`.
All four tests passed in 3.72 s. The unchanged coach archive test passed
20 consecutive runs. External file contention was simulated with injected
PermissionError exceptions. No live antivirus test was performed.
