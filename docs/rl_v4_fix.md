# RL v4 training fix

The old challengers changed both the weights and the planner. The first update
changed 27.2% of greedy decisions on the recovered replay. The tree evaluated
62.5% of nonterminal leaves while another player was acting. All 4,579 replay
seats and outcomes matched the regenerated games.

The revised loop trains on the serving planner's decisions, limits policy drift
with a frozen champion and stops on held-out games. A 160-game pre-gate screens
weak challengers. A separate raw match measures the weights alone. Only a fresh
2,400-game serving match can promote a challenger.

The new planner on unchanged v3a weights won 669/2,400 against three default
v3a bots (27.88%, 95% interval 26.12–29.70%) and 1,059/2,400 against three
heuristics. The audit published `checkpoints/v3a-plus/best.pt` locally. The
38-minute CPU run scored 131 and 138 wins in two 480-game gates requiring 139.
Neither trained model was promoted. A gain from training remains unproven.

## Run and verify

From the repository root, run the task checks and the full suite with the repo venv.

```powershell
.venv\Scripts\python.exe -m pytest -q -x tests/rl_v4_fix
.venv\Scripts\python.exe -m pytest -q
```

With the original v2a and v3a checkpoints in place, use the mini preset for
CPU verification. On the training PC the default command starts or resumes
`v4b` with 28 workers and a 23-hour target. The CUDA run remains untested.

```powershell
.\scripts\train_v4.ps1 -Config configs/mini_v4.yaml
.\scripts\train_v4.ps1
Get-Content runs/v4b/train.log -Tail 20 -Wait
```

See [the full v4 report](rl_v4.md) for the matched controls, search budgets,
latency, publication command and monitoring steps.
