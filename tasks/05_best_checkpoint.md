# Task: best_checkpoint

Read `AGENTS.md` and `docs/rl.md` first. You own `catan/rl/`, `tests/best_checkpoint/`, `docs/best_checkpoint.md`.
This is a small, focused change. Don't refactor unrelated code.

The game server's "Hard AI" loads the newest `checkpoints/**/best.pt`, but training never writes one.

1. During training, after each periodic evaluation, compute a score: the win rate against 3× HeuristicBot,
   with the win rate against 3× RandomBot as a tie-breaker. If it beats the best score so far in this run,
   atomically save the current policy to `checkpoints/<run>/best.pt` (write to a temp file, then
   `os.replace`). Use the same checkpoint format as `latest.pt`, so `NeuralBot` and the server load it unchanged.
2. Store the best score and the update number it came from (in the checkpoint and/or a small
   `checkpoints/<run>/best.json`), and restore them on `--resume`, so a resumed run doesn't overwrite a
   better `best.pt` with a worse one.
3. If no `best.pt` exists yet (fresh run, or resuming an older run that never wrote one), the first
   evaluation always saves `best.pt`; later ones save only on improvement.
4. Log a line when a new best is saved.
5. Tests in `tests/best_checkpoint/`: best.pt is written on an improvement, is not overwritten by a worse
   evaluation, its state survives a resume, and `NeuralBot` loads best.pt. Keep the tests fast (mock or
   minimize evaluation).
6. Update `docs/rl.md` briefly, and write `docs/best_checkpoint.md`.
