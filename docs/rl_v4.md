# RL v4b

## Why v4a stalled

All 53 gates started from v3a and rejected the challenger. The pooled count was 9,112/42,400 (21.49%). Wins ranged from 154 to 189 per 800 games. The first ten gates averaged 166.6 wins and the last ten 175.9. Passing required 225. Each rejection reset the weights, so the generation number mostly tracks a change in sampled data. Each generation averaged 682,809 choices. Mean value MSE was 0.1680.

**The gate measured deployed strength, with a planner mismatch.** Inspection of the actual three checkpoints confirms that v3a used the rollout planner with top three plus heuristic, three samples, one round. Gen‑1 and gen‑53 used the short tree with four worlds and up to six actions. Both used seed 7301 and prior weight 0.08. The self-play teacher was cheaper still, two worlds, four actions, seed 8311, 12% prior noise and 18% sampling. This comparison answers which bot to serve. It cannot isolate weight quality. The earlier same-weight tree check was 82/320 (25.6%) against three default v3a bots and 250/640 (39.1%) against heuristics.

**Raw play fell most clearly in gen‑1.** I disabled all search and rotated each board through four seats. The heuristic column starts at 5,200,000,000 and the raw v3a column at 5,250,000,000. Each column uses identical boards across rows. The v3a mirror is exactly 25% in decisive games by rotation.

| Raw candidate | Three heuristics | Three raw v3a | Relative weight L2 | KL from v3a | Greedy moves changed |
| --- | ---: | ---: | ---: | ---: | ---: |
| v3a | 277/800 (34.63%) | mirror | 0 | 0 | 0 |
| PC gen‑1 | 226/800 (28.25%) | 76/400 (19.0%) | 1.35% | 0.613 | 27.21% |
| PC gen‑53 | 250/800 (31.25%) | 94/400 (23.5%) | 2.02% | 0.590 | 26.21% |
| v3a + one pass on both shards | 282/800 (35.25%) | — | 0.028% | 0.0057 | 1.70% |

KL is mean legal-action KL(v3a ‖ candidate) in nats on 4,579 play‑53 decisions. The small replay fit used the old batch size 1,024, LR 0.00002 and value weight 1. It did **not** reproduce a loss in strength. It is much smaller than even gen‑1 (676,586 examples). KL(target ‖ net) fell from 3.588 on v3a to 0.538 and 0.443 on the PC challengers, while raw wins fell. Better imitation of these soft targets was a poor proxy for play. Gen‑53 includes these shards in training. Its raw head-to-head interval (19.6–27.9%) includes parity, unlike gen‑1 (15.5–23.1%). The evidence supports limiting drift and changing the teacher. It does not identify a single harmful term in the loss.

Two fresh controls isolate the planner. With search off, gen‑1 won 322/1,600 (20.13%, 18.23–22.16%) and gen‑53 won 377/1,600 (23.56%, 21.55–25.70%) against three raw v3a bots from 5,700,000,000. With default v3a rollout settings on **all** seats from 5,750,000,000 they won 74/320 (23.13%) and 80/320 (25%). The larger raw deficit is clear for gen‑1. Gen‑53 is compatible with parity in both controls. The v4a gate measured the combined effect of the changed weights and the tree.

**Value audit.** Replaying seeds 11,053,000,000 through 11,053,000,031 reproduced every observation, mask, seat and outcome exactly. Illegal target mass was zero and the largest absolute target difference was 0.0000084. The positive label fraction was 26.23% of decisions. This is decision-weighted and includes mixed games. The sigmoid predicts the recorded seat's win indicator. Losses and draws get zero. Terminal leaves bypass prediction and credit only the root winner. No alternating sign or seat reversal was found. The old tree encoded the root player correctly, but at 19,574 of 31,297 nonterminal leaves (62.5%) someone else was acting. Another 74 leaves were terminal. Off-turn evaluation differs from the acting-seat training distribution. The rollout planner returns to the root seat's main phase or a terminal outcome. The audit checks this mismatch without assigning it a causal effect size.

Reproduce the checks from the repo root with the supplied gitignored files in place.

```powershell
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
.venv\Scripts\python.exe -m catan.rl.diagnose_v4 --workers 6
```

## Search experiments

Each row uses unchanged v3a weights. All rates are per candidate seat. One board supplies four games, rotating seats. Intervals are nominal Wilson 95% intervals since rotations can correlate. The development screens reuse boards within a seed range.

| Variant | First seed | Three v3a default | Three heuristics |
| --- | ---: | ---: | ---: |
| Top four, nine samples, one round | 5,300,000,000 | 72/320 (22.5%) | — |
| Top three, five samples, two rounds | 5,300,000,000 | 81/320 (25.3%) | — |
| Extra development and ore priority, five samples | 5,300,000,000 | 67/320 (20.9%) | 120/320 (37.5%) |
| Two opening forecasts, five samples, one round | 5,400,000,000 | 88/320 (27.5%) | 144/320 (45.0%) |
| Same plus road extension bonuses | 5,400,000,000 | 84/320 (26.3%) | 148/320 (46.3%) |
| Selected preset, fresh test | 5,500,000,000 | 270/1,000 (27.0%, 24.34–29.84%) | 422/1,000 (42.2%, 39.17–45.29%) |
| Same preset, independent larger test | 5,600,000,000 | 669/2,400 (27.88%, 26.12–29.70%) | 1,059/2,400 (44.13%, 42.15–46.12%) |

The first fresh result was inconclusive. I kept the settings fixed and used a larger independent sample. Only the larger test cleared the head-to-head threshold. The selected preset is the strongest tested by head-to-head point estimate. The screen does not establish an optimum or isolate a gain from sample count alone.

The new `draft` option estimates the intervening picks twice, with greedy opponents and opponents who also plan their pair. For each legal opening it scores expected production, ports, starting cards and the strength left to rivals. It uses the existing leader-aware robber scorer. For main play and pre-roll it uses v3 rollouts over five common public determinizations per candidate, one round, top three plus heuristic and the existing immediate-win check. Zero worlds still selects rollouts. Both new flags default off for old files. No live hidden hands or future random stream enter planning.

### One-core serving

Non-forced `NeuralBot.act` calls over 20 games against heuristics with rotated seats, single-thread BLAS and PyTorch, pinned to one logical processor. Excludes loading, queuing and networking.

| Checkpoint and settings | Decisions | Mean ms | p95 ms | Max ms |
| --- | ---: | ---: | ---: | ---: |
| Default v3a, prior check | 1,090 | 4.17 | 8.47 | 33.90 |
| Original tree on v3a, prior check | 1,006 | 4.40 | 8.93 | 26.31 |
| New preset, first fresh test | 895 | 6.98 | 14.92 | 54.20 |
| New preset, independent test | 973 | 6.30 | 13.52 | 55.80 |
| Mini generation 2 | 978 | 6.83 | 14.34 | 41.59 |

### Publish or audit

The independent test produced `checkpoints/v3a-plus/best.pt` and `best.json` here. After reloading I checked every parameter for exact equality with v3a. The source remains unchanged. The new checkpoint can become the server's newest best. Weights and reports are gitignored. Run this on a machine with the original v3a file to reproduce it. Omit `--publish-plus` for evaluation alone. The command refuses to overwrite an existing best.

```powershell
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
.venv\Scripts\python.exe -m catan.rl.serving --seed 5600000000 --games 2400 --workers 6 --publish-plus
Get-Content runs/serving-5600000000/audit.json
```

Publication requires at least 1,000 games against each field, a head-to-head lower bound strictly above 25%, the original v3a file digest and mean/p95/max at most 150/400/2,000 ms. The command accepts `--checkpoint` and a YAML `--config` with a `serving` mapping to audit another model or budget. Use a fresh seed for a new audit. For instance, the optional `routes: true` adds a road extension preference to the chosen preset. The prior tree remains available via `.venv\Scripts\python.exe -m catan.rl.league checkpoints/v3a/best.pt --tree`.

## What the fixed loop measures

- **Teacher.** The production preset uses exactly the audited rollout planner for self-play and serving. The action selected by the planner becomes a one-hot legal target in relative policy order. No Dirichlet perturbation or soft exploration changes the label. Search uses only the acting seat's public snapshot. In 24% of games one learner plays against a shuffled heuristic, v2a and default v3a. In the remainder all four seats use the teacher. Forced decisions and opponent labels are omitted.
- **Update.** Each generation restarts from the accepted champion with fresh AdamW state. Production uses 2,240 games in shards of 16. The last eight full shards (128 games) are held out. The other 2,112 games supply training rows. Past validation shards remain excluded if the replay window increases. On each legal mask the objective is teacher CE + 0.5 × outcome MSE + 12 × KL(frozen champion ‖ student). LR is 0.000002 and batch size 1,024. Up to three epochs run. Restore the last improving epoch if validation loss stops improving or validation KL exceeds 0.01 nats. Epoch zero is eligible. Check `best_epoch`, `val_kl` and `last_kl` to catch rollbacks. CSV training losses refer to the last attempted epoch and `examples` counts all passes.
- **Promotion.** Each side uses its own serving settings. Generation zero is original v3a. After a promotion both use the same rollout budget. The 160-game screen skips the full gate if its upper 95% bound is below 25% (at most 29 wins). The separate raw-versus-raw check always runs for 400 games. Skipped full-gate columns stay empty and no data is deleted. Only the independent 2,400-game gate can promote (at least 642 wins). Raw comparisons are diagnostic. A win over generation zero can come from the planner alone.
- **Finals.** The last three accepted generations, or all if fewer, play 2,000 games per field against three original v3a and three heuristics. Rank qualifying pairs first, then head-to-head, then heuristic rate. Freeze the selection before independent confirmation. Both stages require at least 538 head-to-head wins and 840 heuristic wins per 2,000. The selected model also has to pass the one-core limits. Production publishes only a qualifying accepted model. If none are accepted, production writes a summary with no winner. A nonpublishing run still evaluates the last challenger in that case. Repeated gates can produce chance promotions.

## Six-worker mini-run

The local run used the actual v3a and v2a weights, six workers, 960 games per generation and 32 held-out games. Both generations trained from v3a and selected epoch three. The mini used LR 0.000004, KL weight 4 and cap 0.04. The two generations took 639 and 708 seconds before finals. Total elapsed including finals was 38.02 minutes (2,281.26 seconds). Additional CPU controls shared this machine during part of the run.

| Gen | Choices | Games/h | Validation before → after | KL | Pre /160 | Raw /400 | Gate /480 | Wilson 95% | v3a-plus control /480 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 150,373 | 11,907 | 1.626 → 1.396 | 0.0121 | 41 | 89 | 131 (27.29%) | 23.50–31.45% | 132 |
| 2 | 151,708 | 10,141 | 1.798 → 1.527 | 0.0134 | 46 | 86 | 138 (28.75%) | 24.88–32.96% | 134 |

Neither passed. The cutoff was 139 wins. Replaying the exact gate boards with v3a-plus gives the control column. Across both gates the fitted weights added only three wins over the same planner with v3a weights (269 versus 266 in 960). This does not demonstrate a learned improvement.

The nonpublishing diagnostic therefore took generation 2 into the finals. Selection on 1,000 games per field gave 269 against default v3a (26.9%, 24.24–29.73%) and 411 against heuristics (41.1%, 38.09–44.18%). Independent confirmation gave 293 (29.3%, 26.56–32.20%) and 420 (42.0%, 38.98–45.08%). Confirmation cannot reverse the failed gate or selection. No trained checkpoint was published.

**Budget choice.** At the independent teacher estimate of 27.875%, the expected count in 480 games is 133.8. Even 800 gives 223 expected wins against a threshold of 225. Production uses 2,400 with 669 expected wins and a cutoff of 642. Assuming independent games at this fixed rate, the nominal chance of passing rises from 31% (480) or 45% (800) to 90% (2,400). The rates are estimates and seat rotations are correlated.

**Update choice.** I retrained from v3a for one pass on the same 146,220 generation 2 training decisions with LR 0.000002, KL weight 12, cap 0.01 and the same validation split. Validation KL fell to 0.000872 and the anchored objective improved from 1.7985 to 1.7596. Losses with different penalty weights are not directly comparable. On 1,600 fresh raw games starting at 5,800,000,000 the smaller update went 404/1,600 (25.25%) versus the three-epoch mini's 398/1,600 (24.88%). Both intervals include 25%. I chose the smaller update's LR, penalty and cap for the larger PC dataset to limit drift. Production allows up to three improving epochs. This exact combination with 2,240 games has not run locally. If `best_epoch` repeatedly stays zero, reduce LR first and inspect `last_kl`. If raw stays flat and only the first promotion wins, compare the weights to v3a-plus with identical serving settings before attributing further gains to learning.

## Launch and monitor

Keep the gitignored `checkpoints/v2a/best.pt` and `checkpoints/v3a/best.pt` in place. The plus checkpoint is optional. From the repo root in PowerShell on the training PC run

```powershell
.\scripts\setup_train_machine.ps1
.\scripts\train_v4.ps1
```

The default `configs/v4.yaml` names the run `v4b` and requires CUDA. Leave the locked foreground process open. Check for `device=cuda workers=28`. Monitor from another terminal.

```powershell
Get-Content runs/v4b/train.log -Tail 20 -Wait
Import-Csv runs/v4b/generations.csv | Select-Object -Last 5 generation,champion,best_epoch,val_kl,pre_wins,skipped,raw_rate,wins,accepted,seconds
Get-Content runs/v4b/progress.json -Tail 25
nvidia-smi
Get-Content runs/v4b/summary.json
```

The target is 23 hours, including a reserve for up to eight final matches estimated from the pre-gate and gate times. The 512-generation cap is a backstop. A running generation or final match may overrun the estimate. GPU utilization is bursty. The 28-worker RTX 3060 run has not been timed. Retain the full run directory for restart. Repeat the same command after interruption. The manifest checks settings and source hashes. Completed shards, training stages and individual matches are reused. Changed settings require a new run name. Use a different seed offset for a separate experiment.

For production generation g, add 1,000,000 × g to each of 211 billion (training), 321 billion (pre-gate), 331 billion (raw) and 221 billion (full gate). Selection and confirmation start at 231 and 241 billion. Mini adds 50 billion to each. These ranges exclude v4a, development screens and serving audits. Evaluation uses four rotations per board with draws retained in the denominator.

```powershell
.\scripts\train_v4.ps1 -Config configs/smoke_v4.yaml
.\scripts\train_v4.ps1 -Config configs/mini_v4.yaml
.venv\Scripts\python.exe -m pytest -q
```

I also checked the original checkpoint files with rotating learner seats over four games each from seed 5,900,000,000. All 154 v1 and 188 v2a decisions matched direct greedy inference. All 207 v3a decisions matched the original rollout implementation from git.

The two-generation smoke completed through both final fields. The full suite passed 125 tests using a workspace temporary directory and the pytest cache disabled. The first concurrent run timed out in the existing browser-loop test. The idle rerun passed with one Starlette deprecation warning.
