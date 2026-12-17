# Four-player PPO

## Launch on Windows

Run these commands in PowerShell at the repo root with Python 3.11+ and a compatible NVIDIA driver.

```powershell
.\scripts\setup_train_machine.ps1
.\scripts\train.ps1 -Config configs/full.yaml -Run league01
Get-Content runs\league01\train.log -Wait -Tail 20
Import-Csv runs\league01\metrics.csv | Select-Object -Last 5
nvidia-smi
```

Setup creates the venv when needed and verifies a CUDA allocation. Use `-Python C:\path\to\python.exe` if the Python launcher is unavailable. The default wheel index is cu126. Override `-CudaIndex` for other drivers using the [PyTorch wheel list](https://pytorch.org/get-started/previous-versions/).

The launcher starts a hidden process, writes its PID to `runs/<run>/train.pid` and appends to the log. Repeat the command after a crash. Keep the entire `checkpoints/<run>/` directory together. The atomically replaced `latest.pt` stores parameters, Adam state, config, completed update, last CSV row and references to the active policy snapshots. Update-specific seeds reconstruct the next rollout and shuffle. A partial update is repeated. Resume reconciles the CSV with the last committed row. Only change the total update target, device or evaluation schedule when resuming. Use a fresh run name for other changes.

## CPU checks and evaluation

```powershell
.venv\Scripts\python.exe -m pip install -e ".[rl,test]"
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m catan.rl.train --config configs/smoke.yaml --run rl-smoke
.venv\Scripts\python.exe -m catan.rl.train --config configs/smoke.yaml --run rl-smoke --resume
.venv\Scripts\python.exe -m catan.rl.evaluate checkpoints\rl-smoke\latest.pt --games 200 --workers 4
```

Evaluation plays the greedy policy against three copies of each baseline. Game seeds are fixed across evaluations and distinct within each matchup. Each seat gets equal games. Rates use all games including draws, with 95% Wilson intervals. The full config evaluates 80 games per baseline every 25 updates. In the CSV, blank evaluation fields mean unscheduled. A missing heuristic yields zero scheduled games against it, and its league slots use the current policy. A missing random bot uses a labeled uniform fallback.

The first scheduled evaluation writes `checkpoints/<run>/best.pt` for Hard AI. Later evaluations replace it only for a higher win rate against three HeuristicBots, breaking ties by win rate against three RandomBots. Resume continues training from `latest.pt` and restores the winning score and update from `best.pt`. See [best checkpoint](best_checkpoint.md) for details.

For the arena or UI, use `from catan.rl.agent import NeuralBot` and `NeuralBot("checkpoints/league01/best.pt", "cpu", greedy=True)`. The latest and numbered snapshots also work. Set `greedy=False` for masked sampling.

## Design

- The actor sees only its public snapshot and legal actions. Tiles (19 x 9), vertices (54 x 21), edges (72 x 4) and 91 global features flatten to 1,684 floats. Ownership and seat statistics rotate clockwise. Robber victims rotate with the mask and map back to engine IDs on play.
- Two ReLU layers share features between a masked policy and a sigmoid win estimate. The fixed topology makes a dense network cheap for small CPU batches. Shared linear settlement and city scores let the network reuse local production, ownership and port features across vertices.
- The full preset runs 28 spawned workers with six concurrent games each. Workers use single-threaded NumPy inference grouped by policy to avoid loading CUDA in every Windows process. The learner uses PyTorch on CUDA when available. Rollouts and optimization run in sequence, so intermittent GPU activity is expected.
- Each game reserves one current seat. Other seats independently draw 55% current, 25% historical and 20% heuristic. Each worker samples one historical policy from the last eight snapshots, saved every 50 updates. Unfilled historical slots use the current policy.
- Forced moves advance without training samples. Only current seats enter PPO. GAE follows each seat across its own decisions, with zero terminal bootstrap. The last decision receives 1 for winning and 0 otherwise, plus optional signed VP changes since each decision. The full preset starts at 0.02 per VP and reaches zero after 2,000 updates. Set `shaping: 0` to disable. The value target includes shaping while enabled. Advantages are normalized across the update, with clipped policy ratios, squared value loss, entropy bonus and gradient norm clipping.
- The training win fraction is wins divided by learning seats. It includes games against other learning seats, so use the two fixed-baseline evaluation rates to track progress.

## CPU smoke output

Measured 50.71 seconds wall time with Windows, Python 3.13.5 and CPU PyTorch 2.8.0, including imports. The initial smoke run used a temporary copy of the repo venv launcher with a matching Python runtime because the sandbox denied the original base interpreter. A second run via scripts/train.ps1 in the restored repo venv reproduced the same decisions, losses and evaluation results. Relaunching the completed run preserved the three CSV rows.

```text
run=rl-smoke device=cpu workers=2 start=1 updates=3
update=1 games=4 decisions=1635 wins=4/16 draws=0 loss=0.00682 entropy=1.7274 bonus=0.0200 seconds=6.723
update=2 games=4 decisions=1178 wins=1/12 draws=1 loss=-0.00632 entropy=1.7667 bonus=0.0100 seconds=1.607
vs 3x RandomBot 0/4 (0.0%), 95% CI [0.0%, 49.0%]
vs 3x HeuristicBot 0/4 (0.0%), 95% CI [0.0%, 49.0%]
update=3 games=4 decisions=192 wins=0/11 draws=0 loss=-0.00044 entropy=1.9723 bonus=0.0000 seconds=0.625
```

These 12 training games exercise the pipeline. Four evaluation games per matchup leave wide uncertainty. Playing strength and throughput on the RTX 3060 remain unmeasured.
