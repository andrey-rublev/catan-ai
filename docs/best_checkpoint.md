# Best policy checkpoint

Run a short CPU training job and the focused tests from the repo root.

```powershell
.venv\Scripts\python.exe -m catan.rl.train --config configs/smoke.yaml --run best-smoke
.venv\Scripts\python.exe -m pytest -q tests/best_checkpoint
```

The first scheduled evaluation saves `checkpoints/best-smoke/best.pt`, even with zero wins. Each later evaluation compares the win rate against three HeuristicBots first, then the win rate against three RandomBots. An exact tie keeps the earlier policy. If HeuristicBot is unavailable, its score is -1 so any measured rate takes precedence. With `eval_every: 0`, training skips evaluation and leaves any existing best untouched.

Both `latest.pt` and `best.pt` store `best_score` as the pair of rates in comparison order and `best_update` as the winning update number. Training writes the winning checkpoint to `best.tmp`, atomically replaces `best.pt` and logs the new best. Hard AI can load it directly through `NeuralBot`.

Use the same training command with `--resume` to continue from `latest.pt`. Training reads the winning record from `best.pt` even if the last update stopped between the two writes. For an older run without `best.pt`, the next scheduled evaluation establishes the first best.
