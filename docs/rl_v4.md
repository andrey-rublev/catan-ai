# RL v4 expert iteration

The CPU checks verified the pipeline and latency. They did **not** establish a stronger Hard AI. No new best checkpoint was published. The full 28-worker CUDA run and the 2,000-game tournaments remain for the training PC.

## Run and monitor

From the repository root in PowerShell, use the existing environment or run the setup script on the CUDA machine. Keep the actual v2a and v3a checkpoints in place. Both are gitignored.

```powershell
.\scripts\setup_train_machine.ps1
Get-Item checkpoints/v2a/best.pt, checkpoints/v3a/best.pt
.\scripts\train_v4.ps1 -Run v4a
```

The launcher holds an exclusive lock and runs in the foreground. In another terminal use

```powershell
Get-Content runs/v4a/train.log -Tail 20 -Wait
Import-Csv runs/v4a/generations.csv | Select-Object -Last 5
Get-Content runs/v4a/progress.json -Tail 25
nvidia-smi
Get-Content runs/v4a/summary.json
```

Check for `device=cuda workers=28`. GPU use comes in bursts between CPU self-play and matches. Check the CSV for sampled decisions, games/hour, replay examples, cross-entropy, value MSE, gate results, acceptance and elapsed seconds. Generation zero denotes v3a. The default run allows 512 generations or about 23 hours, whichever comes first. After each gate it estimates the cost of another generation and reserves eight full matches at measured gate speed for the largest possible shortlist and confirmation. This is an estimate. A running generation and the final matches finish even if they take longer.

Repeat the same command to resume. Keep the whole run directory, including compressed replay shards, model files and NumPy exports. Budget roughly 200 MB per generation based on local shard sizes, with headroom for longer games. Only the newest three generations feed the learner. The manifest checks settings and both input digests. Use a fresh run name for changes. Progress is saved during generation and at stage boundaries. Completed shards and final matches are reused. An interrupted learner or gate restarts that stage. Elapsed time excludes downtime and can omit the unfinished portion since the last progress write.

## What changed

- The existing `NeuralBot` reads the embedded search settings. Zero or absent `worlds` preserves the previous planner. The v4 preset searches four sampled worlds with up to six root actions each. Self-play uses two worlds and four actions. The architecture stays at width 512 and four residual blocks. The local results give no evidence that model capacity is the bottleneck.
- The planner starts from the acting seat's public view and legal IDs. The v3 determinizer deals opponent resources subject to public counts and the bank, samples hidden development cards and deck order, and seeds future rolls and theft independently of the live game. It approximates missing history, including spent non-knight cards. Siblings share the same world. Fixed budgets and seeds make decisions reproducible.
- The policy prior and heuristic choice order the root actions. A tactical scan checks immediate scoring wins before pruning. A shallow tree branches again during the same turn, typically comparing an immediate purchase with saving resources. The NumPy mirror scores all nonterminal leaves from the root seat's perspective in one batch. The planner takes the best child value within each world, averages across worlds, adds prior and build preferences and applies a softmax with temperature 0.045. This is a limited approximation. Some leaves are off-turn positions and the value head learns from acting positions. Opening settlements retain v3's pair search. Free and setup roads use the heuristic. Robber scoring considers production, visible points and development counts. Those specialized phases use softened scores around the selected move.
- Each generation starts from the accepted champion, initially v3a. Workers play 4,480 games in shards of 16. In 76% of games all four seats search. The rest mix one searching learner with a heuristic, v2a and v3a in shuffled seats. Only non-forced learner decisions produce examples. The root prior mixes in 12% Dirichlet noise and play samples the improved distribution 18% of the time. Replay stores public features, the mask, relative action probabilities, seat and terminal win indicator. Losses and draws have target zero.
- The CUDA learner shuffles shards and rows and trains for one epoch on the replay window with AdamW, masked soft-target cross-entropy and outcome MSE. Each challenger plays 800 games with three copies of the incumbent using their serving searches. Promotion requires the lower 95% Wilson bound to exceed 25%. Rejected weights never become the next teacher. Their self-play data remains eligible for replay.

## League and publication

Each board seed is played four times, rotating every entry through every seat. Fields share the same boards across candidates. The table reports per-seat wins, appearances, rate, Wilson endpoints and share of game wins. Draws stay in the denominators. Wilson intervals are nominal because rotations on one board can be correlated. Repeated gates also give multiple opportunities for a chance promotion.

For generation g, training starts at 11,000,000,000 + 1,000,000 g and gating at 21,000,000,000 + 1,000,000 g. Selection starts at 31,000,000,000 and confirmation at 41,000,000,000. Nonpublishing runs add 50,000,000,000 to these bases. Use a fresh seed for each separate audit.

```powershell
.venv\Scripts\python.exe -m catan.rl.league checkpoints/v3a/best.pt --tree --games 320 --workers 6 --seed 4200000000
.venv\Scripts\python.exe -m catan.rl.league runs/v4a/gen-1.pt --field candidate,candidate,v3a,v3a --seed 4500000000
.venv\Scripts\python.exe -m catan.rl.league runs/v4a/gen-1.pt --field candidate,v3a,heuristic,v2a --seed 4600000000
```

The first command overrides the candidate's search with the v4 serving preset. The others use embedded settings. The default field is one candidate and three v3a search bots.

The last three accepted generations, or all if fewer, each play 2,000 games against three v3a search bots and 2,000 against three heuristics. Candidates qualifying on both measures rank first, then head-to-head win rate, then heuristic win rate. The choice freezes before another 2,000 games per field on independent boards. Both stages require a head-to-head lower bound above 25% and at least 42% against heuristics. The aspirational rates are 32% and 48%. Only a qualifying, confirmed champion gets `checkpoints/<run>/best.pt` and `best.json`. Otherwise read `published: false` in the run summary. Smoke always disables publication and exercises the final stages with the latest challenger if none passed.

## CPU measurements

```powershell
.\scripts\train_v4.ps1 -Run smoke-v4-verified -Config configs/smoke_v4.yaml
.venv\Scripts\python.exe -m pytest -q
```

The final smoke run took 16.32 seconds on Windows with CPU PyTorch 2.8.0. A repeat skipped the completed run in 1.75 seconds. Four games per generation produced 559 and 884 examples. Gate scores were 0/4 and 1/4. Generation two scored 1/4 against v3a and 2/4 against heuristics in diagnostic selection, then 1/4 and 3/4 in confirmation. Neither generation passed. All 116 tests passed with a workspace pytest temporary directory and the cache plugin disabled.

A separate six-worker pilot with production search and mixing, 96 games and eight games per shard recorded 14,507 decisions at **18,895 games/hour** including shard writes. The pilot challenger lost its small gate with 6/32 wins. This measures local self-play throughput only. The RTX 3060 and 28-worker throughput are unmeasured.

All comparisons below used unchanged v3a weights. The first two rows use the legacy evaluator's 320 consecutive seeds starting at 4,100,000,000 with rotating seats. The last two use the league's four rotations per seed.

| Search | Opponents | First seed | Wins | Rate | 95% Wilson |
| --- | --- | ---: | ---: | ---: | ---: |
| v3 | 3 heuristic | 4,100,000,000 | 138/320 | 43.1% | 37.8-48.6% |
| v4 | 3 heuristic | 4,100,000,000 | 128/320 | 40.0% | 34.8-45.5% |
| v4 | 3 v3a with search | 4,200,000,000 | 82/320 | 25.6% | 21.2-30.7% |
| v4 | 3 heuristic | 4,400,000,000 | 250/640 | 39.1% | 35.4-42.9% |

An ore-heavy static opening won 103/320 against heuristics. Restoring the original opening raised that to 126/320. Build preferences and leader-aware robber scoring yielded 128/320. A second opening variant using two rankings of intervening picks scored 122/320 and tied the direct result at 82/320. Extra trade and development bonuses won 129/320, too little improvement to retain. These are development comparisons on reused seeds. The fresh heuristic result remains below the requested floor.

Single-core timings cover non-forced `NeuralBot.act` calls over 20 games per planner against three heuristics, rotating seats from seed 4,300,000,000. The process was pinned to logical CPU 0 with single-thread BLAS and Torch. Set `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `OMP_NUM_THREADS` to 1 before starting the server. Loading, networking and queues are excluded.

| Planner | Decisions | Mean | p95 | Max |
| --- | ---: | ---: | ---: | ---: |
| v3 | 1,090 | 4.17 ms | 8.47 ms | 33.90 ms |
| v4 | 1,006 | 4.40 ms | 8.93 ms | 26.31 ms |
