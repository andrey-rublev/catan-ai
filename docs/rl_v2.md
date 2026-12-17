# RL v2 training

## Launch and monitor

From the repo root on the training PC, run the CUDA setup once, then start a named run in PowerShell.

```powershell
.\scripts\setup_train_machine.ps1
.\scripts\train_v2.ps1 -Run league02
```

The driver runs in the foreground and appends to `runs/<run>/train.log`. Keep that terminal open. In a second terminal use the following commands during the relevant stages.

```powershell
Get-Content runs\league02\train.log -Tail 20 -Wait
nvidia-smi
Get-Content runs\league02\bc-eval.json
Import-Csv runs\league02\metrics.csv | Select-Object -Last 5
Import-Csv runs\league02\metrics.csv | Where-Object heuristic_games | Select-Object -Last 5
Get-Content checkpoints\league02\best.json
```

Check for `BC device=cuda` and `device=cuda` at PPO startup. The default `auto` falls back to CPU. Generation, rollouts and baseline matches run on CPU, so GPU use is intermittent.

Rerun the same command to resume. Keep the run's data, checkpoints and logs together. Generation skips atomically completed shards. BC resumes from the last finished epoch in `bc-progress.pt`. The selected epoch is saved as `bc.pt` and initially as `latest.pt` at update zero. A completed BC evaluation is reused.

PPO resumes its optimizer, league and metrics from `latest.pt` and repeats any incomplete update. If a crash occurred after writing a winning `best.pt` but before replacing `latest.pt`, the trainer recovers that completed update from `best.pt` and preserves its numbered snapshot. The driver holds a per-run lock. Use a fresh name for changes to the model, dataset or training hyperparameters. Increasing the PPO update target is supported.

## Training design

- **Data.** The driver records 200,000 four-player heuristic games under `data/imitation/<run>/` with 28 spawned workers. The first 4,000 games form a disjoint validation set with default weights. In 20% of training games on average, each seat independently varies resource and positional weights by up to 20%. Game seeds determine both board and jitter, independent of worker scheduling.
- **Shards.** Each compressed NPZ covers up to 32 games. Every decision, including forced moves, stores `obs` (1,684 float32 features), `mask` (330 booleans), `action` (policy index), `seat` and `outcome` (1 for the winning seat, 0 for losses and draws). Robber targets use the same relative seats as the policy. `offsets`, `seeds` and `jittered` identify the games. Observations use only the acting player's public view.
- **Behaviour cloning.** Shuffle shards and rows each epoch and prefetch one shard. Optimize masked cross-entropy plus 0.5 times win-probability MSE. Use Adam at 0.001, with a 10× rate for the direct site weights because they multiply normalized production features. Keep the lowest combined validation loss across up to 12 epochs, stopping after two unimproved epochs. Track top-1 agreement overall and separately for moves with two or more choices. Greedy BC evaluation plays 400 games against each baseline with balanced seats.
- **PPO.** The existing trainer loads BC weights into a fresh optimizer. The learning rate rises linearly to 0.0001 over 100 updates. The coefficient on masked KL(BC ‖ current) starts at 0.1 and reaches zero at update 1,501. Reference logits are frozen and reused across PPO epochs. A zero coefficient disables KL. A zero annealing duration keeps a configured coefficient constant. CSV `bc_kl` is zero when the term is disabled.
- **League.** Each update collects 336 games (28 workers × 12). One seat always learns. Other seats independently draw 40% heuristic, 25% historical and 35% current, with historical slots falling back to current until the first snapshot. Save every 50 updates and keep 40 numbered opponents, evicting the oldest non-best entry. Every 100 updates, greedy evaluation plays 400 games per opponent type on the same seeds as BC. `best.pt` and `best.json` rank PPO results by heuristic win rate, then random win rate, retaining the earlier exact tie. BC remains independently available.
- **Value and model choice.** The v1 checkpoint available here contained weights without a value-loss history. The smoke validation MSE rose to 0.26387 at the selected epoch versus 0.19757 for a constant 0.25 estimate. With just 20 training and four validation games, this suggests overfitting and gives little evidence about capacity. I retained the v1 256-wide MLP and sigmoid head, disabled VP shaping to keep terminal targets aligned with win probability, and added a measured constant baseline. Compare `val_value_mse` with `baseline_mse` on the full split. PPO `value_loss` uses GAE targets and has a different scale. Existing `NeuralBot` loads BC and PPO checkpoints unchanged.

For standalone BC with a shared dataset, use a separate run name. The train command includes BC evaluation.

```powershell
.venv\Scripts\python.exe -m catan.rl.imitation generate --games 200000 --workers 28 --out data/imitation
.venv\Scripts\python.exe -m catan.rl.imitation train --config configs/v2.yaml --data data/imitation --run standalone
.venv\Scripts\python.exe -m catan.rl.train --config configs/v2.yaml --run standalone --resume
```

## CPU smoke verification

```powershell
.\scripts\train_v2.ps1 -Run smoke-v2-verified -Config configs/smoke_v2.yaml
.venv\Scripts\python.exe -m pytest -q tests/rl_v2
```

The driver finished in **11.33 seconds** on Windows with Python 3.13.5 and PyTorch 2.8.0+cpu. Selected output follows.

```text
generation shards=6/6 decisions=8208 decisions/sec=5804.1
BC epoch=1 train_loss=1.10651 val_loss=1.11076 val_value_mse=0.20665 baseline_mse=0.19757 top1=64.69% choice_top1=40.87% stale=0
BC epoch=4 train_loss=0.83330 val_loss=1.10801 val_value_mse=0.33476 baseline_mse=0.19757 top1=67.37% choice_top1=45.37% stale=1
BC best epoch=3 validation top1=68.51% choice_top1=47.28%
vs 3x RandomBot 2/4 (50.0%), 95% CI [15.0%, 85.0%]
vs 3x HeuristicBot 0/4 (0.0%), 95% CI [0.0%, 49.0%]
Warm-started PPO from checkpoints\smoke-v2-verified\bc.pt
run=smoke-v2-verified device=cpu workers=2 start=1 updates=3
vs 3x RandomBot 1/4 (25.0%), 95% CI [4.6%, 69.9%]
vs 3x HeuristicBot 0/4 (0.0%), 95% CI [0.0%, 49.0%]
New best saved to checkpoints\smoke-v2-verified\best.pt update=3 score=(0.0, 0.25)
update=3 games=4 decisions=288 wins=0/11 draws=0 loss=0.00315 entropy=1.5452 bonus=0.0000 lr=0.0001 kl=0.00000 kl_coef=0.0000 seconds=0.204
Pipeline complete
```

A second invocation skipped all four stages. The smoke run verifies execution only. GPU throughput and the win-rate target remain unmeasured. Since the best policy is selected over many evaluations, confirm its strength on new seeds after training. For evidence of beating parity, check whether the heuristic 95% Wilson lower bound exceeds 25%.

```powershell
.venv\Scripts\python.exe -m catan.rl.evaluate checkpoints\league02\best.pt --games 2000 --workers 28 --seed 2000000000
```
