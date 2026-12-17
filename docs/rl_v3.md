# RL v3

## Measured on CPU

Search on the existing v2a weights cleared the 30% target against three HeuristicBots. Each policy played the same 2,000 new game seeds starting at 2,800,000,000, 500 games per seat. Draws count in the denominator.

| Policy | Wins | Rate | 95% Wilson interval |
| --- | ---: | ---: | ---: |
| v2a greedy | 483 | 24.15% | 22.3–26.1% |
| v2a with search | 741 | 37.05% | 35.0–39.2% |

The gain was 12.90 percentage points, or +106.7 on a 400-point log-odds scale against this field. This compares win odds against identical opponents. It does not estimate head-to-head Elo. An earlier 400-game development check starting at 2,700,000,000 yielded 112 greedy wins and 135 search wins. The larger check included an immediate-win check and tighter starting-hand constraints. The strength of the trained residual model is still unknown.

I timed `NeuralBot.act` on non-forced decisions in 12 games per model, rotating seats from seed 2,900,000,000, with OpenBLAS and OpenMP set to one thread. This excludes checkpoint loading, server queuing and networking. The residual latency check used random weights and the production dimensions.

| Search model | Decisions | Mean | p95 | Maximum |
| --- | ---: | ---: | ---: | ---: |
| v2a | 697 | 6.9 ms | 16.6 ms | 57.1 ms |
| Residual | 668 | 9.8 ms | 22.2 ms | 64.1 ms |

Reproduce the larger comparison or run a quick pipeline check from the repository root.

```powershell
.venv\Scripts\python.exe -m catan.rl.evaluate checkpoints/v2a/best.pt --compare --heuristic-only --games 2000 --seed 2800000000 --workers 6
.\scripts\train_v3.ps1 -Run smoke-v3-verified -Config configs/smoke_v3.yaml
.venv\Scripts\python.exe -m pytest -q tests/rl_v3
```

The CPU driver logged 13.74 seconds for 16 games, 3,195 choices, two BC epochs, three PPO updates, selection and confirmation. Repeating it skipped completed work in 2.91 seconds. Validation agreement reached 40.89%. Confirmation gave BC 2/4 against random and 0/4 against heuristic. The selected PPO policy scored 0/4 raw and 1/4 with search against heuristic. Raw v2a won the selection tie and scored 0/4 in confirmation. These tiny samples check wiring only. The smoke preset keeps checkpoints under `runs/<run>/checkpoints/` to avoid replacing the server default.

I also ran an isolated CPU check with all 2,121,119 parameters, eight imitation games, one PPO update and four games per matchup. It completed through publication and reload. The production seed range below excludes that check.

## Training PC

Use the repository venv and make sure the gitignored teacher file `checkpoints/v2a/best.pt` is present on the training PC. The full preset requires CUDA. From PowerShell run

```powershell
.\scripts\setup_train_machine.ps1
.\scripts\train_v3.ps1 -Run league03
```

Leave the foreground driver open. In a second terminal use

```powershell
Get-Content runs/league03/train.log -Tail 20 -Wait
nvidia-smi
Import-Csv runs/league03/metrics.csv | Select-Object -Last 5
Get-Content runs/league03/selection.json
Get-Content runs/league03/summary.json
```

Relaunch the same command after interruption. Keep the run, dataset and checkpoint folders together. The driver locks the run and checks the config and teacher digest. It reuses completed shards, BC epochs, PPO updates and per-candidate evaluations. Interrupted work repeats at the corresponding boundary. Use a new name for changed settings. The 8–12 hour target is a planning estimate for 28 workers and an RTX 3060. PPO stops at 6,000 updates or approximately 6.5 hours of accumulated update time after at least three evaluations. Generation, BC, checkpoint writes and final matches add time. GPU throughput and total duration have not been measured here.

## Model and training

- A positive `blocks` selects a residual MLP. Production uses width 512 with four pre-LayerNorm bottleneck blocks. The network pools resource production by seat and adds context-dependent scores to the shared settlement and city heads. The NumPy worker mirrors PyTorch. Checkpoints store `hidden` and `arch.blocks`. Missing architecture metadata selects the original MLP.
- One million heuristic games include 10,000 validation games and a 25% chance of weight jitter in training. Forced decisions are omitted. BC mixes 75% masked action cross-entropy and outcome MSE with 25% frozen v2a policy KL and value MSE. Both terms weight the value objective by 0.5. Validation uses actual actions and outcomes. Four ordered prefetch slots overlap shard decompression with CUDA training.
- PPO starts from the best validation epoch, decays its BC penalty over 1,200 updates and samples 55% heuristic, 15% historical and 30% current opponents in the other seats. This run uses PPO in place of expert iteration. The independent comparisons measure whether training adds value.

## Public search

`SearchBot` plans the opening settlement pair by simulating intervening heuristic placements and scoring production, complementary resources, ports and starting cards with a policy prior. It uses the heuristic for free and setup roads and robber targeting, and the policy for discards. In pre-roll and main play, it examines the top three actions plus the heuristic choice and checks immediate scoring wins. Each candidate gets the same three sampled worlds. Fast heuristic continuations stop at the next own main phase or game end. The score combines mean win estimates or outcomes with the policy prior and a smaller heuristic bonus. Budgets count simulations, so timing jitter cannot change the move.

Each simulation starts from the acting seat's public snapshot. Opponent resources respect the bank, known hand and public counts. Initial hands respect possible second sites. Development cards account for knights played, publicly known counts, hidden points and remaining supply. The snapshot omits the identities of spent non-knight cards, so those are sampled. The sampler approximates beliefs from the current snapshot without reconstructing the whole game history. Future rolls and steals use an independent RNG. No live hidden hand, deck order or engine RNG is copied.

## Selection and deployment

Training evaluates 240 games per baseline every 100 updates from seed 1,000,000,000. These matches only shortlist three PPO snapshots. Each finalist, BC and v2a plays both raw and with search against three HeuristicBots on 2,000 matched games from seed 3,110,000,000. Higher win rate wins, favoring raw on an exact tie. Selection freezes before a separate 2,000-game confirmation starting at 3,110,002,000. BC also plays 2,000 random-baseline games. Confirmation cannot change the choice.

Only after confirmation does the driver publish `checkpoints/<run>/best.pt` and `best.json`. The latter mirrors `runs/<run>/summary.json`. Read `bc`, `trained`, `trained_search`, `best_search`, its matched `search_control`, and `deployed` for confirmation results. The full selection table stays separate under `selection`. A teacher win retains the existing weights with the selected inference settings.

The server already loads the newest best through `NeuralBot`. A checkpoint's embedded `search` settings enable planning for greedy play. Existing files stay unchanged. For single-thread serving set `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `OMP_NUM_THREADS` to 1 before server startup. The evaluation CLI honors embedded settings, accepts `--search` or `--no-search` overrides and defaults to seed 3,000,000,000. Pick an unused seed range for each new audit.
