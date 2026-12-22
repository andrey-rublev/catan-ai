# Autonomous roadmap (user away 2026-12-19 → 2026-12-28)

The orchestrator (Claude) wakes twice a day, runs `python tools/autopilot_status.py`, and advances this queue.
Astra (Codex `gpt-6.3-astra`) does all coding. Claude only launches, verifies (pytest), commits (~3 commits per large
change, no Claude attribution), pushes, deploys to the PC and records progress here. Codex usage can be spent fully. Claude
usage must stay small.

## Rules for each wake-up
1. Run `python tools/autopilot_status.py`. Codex usage is to be used heavily. Keep up to 3 Astra agents running at once, as long as
   no two own the same files or directories. When committing while others run, `git add` only the finished agent's paths.
2. If an agent finished (its status log ends in DONE) and isn't yet marked done below:
   - Run `.venv\Scripts\python.exe -m pytest -q`.
   - If green, commit in about 3 focused commits, push, and mark it `[x]` with a one-line result.
   - If red, relaunch it with a `--message` file that pastes the failures. Use `--resume <thread>` (the thread id is in `logs/agents/<name>.jsonl`).
3. Launch the next unchecked laptop item with `powershell -File tools\launch_astra.ps1 -Brief tasks\<file> -Name <name>`.
   It runs through Windows Task Scheduler (task `catan-astra-<name>`) and survives the session. To resume a dead or failed agent, add `-Resume <thread> [-Message <file>]`. An agent whose status log has no DONE and no running `astra.py` process has died: resume it. `astra.py` waits for Codex usage resets by itself.
4. PC training:
   - **Run finished** (summary.json exists):
     - Evaluate its `best.pt`, if any, on the PC with `catan.rl.serving --checkpoint <best> --seed <fresh> --games 2400 --workers 28`
       against v3a-plus.
     - Install it on the laptop under `checkpoints/<run>/` only if it beats v3a-plus head to head with a lower 95% bound above 25%,
       and stays ≥ 41% vs heuristics.
     - Then start the next PC item.
   - **PC rebooted and the run died unfinished:** relaunch the same command. It resumes.
   - **0 accepted generations after about 12 h:** let it finish anyway, but note it here.
5. Append a dated line to the log at the bottom. Keep wake-ups short.

## Queue
- [x] PC: v4b training. Finished: 285 generations, only gen 1 accepted; confirmation 27.6% vs 3x v3a, 39.6% vs heuristics (< 41%), so not installed.
- [x] Laptop: `tasks/11_bot_styles.md` (name `bot_styles`). Varied opponent styles + gauntlet eval. Done, committed ea4290c.
- [x] Laptop: `tasks/12_trading.md` (name `trading`). Player-to-player trading in engine, bots, UI; old models stay compatible. Done (fb3893b..6a53d41): opt-in flag, 418-action space, sole heuristic proposer 31.3% vs 26.1% control.
- [x] Laptop: `tasks/15_search_v2.md` (name `search_v2`). Smarter serving search using the unused latency budget. Done (d830d18): v3a-search2 30.0% vs 3x v3a-plus (LB 28.2%), 48.5% vs heuristics, p95 15 ms; new champion. Resumed once to fix an unreadable checkpoint ACL.
- [x] Laptop: `tasks/13_ui_polish.md` (name `ui_polish`). Premium UI pass with Playwright review. Done, committed cc27848.
- [x] (laptop 7558488; PC run v5a finished 2026-12-21 05:58: 176 generations, only gen 35 accepted, final confirmation 625/2400 = 26.0% vs champion (LB 24.3%), 48% vs style gauntlet; not installed) Laptop then PC: `tasks/14_rl_v5.md`. Train with trades and the style pool as opponents,
      start from the best champion, gate against v3a-plus and the gauntlet, ~20 h on the PC.
- [x] Laptop: `tasks/22_coach_ui.md` (name `coach_ui`). Coach mode, win-chance graph, replays/history, difficulty ladder. Done (9d510cb..32943f3).
- [x] Laptop: `tasks/20_next_brief.md` (name `next20`, wrote `tasks/21_combined_search.md`). Combine and tune near-misses. Done (bf229d1, 6510f8c): **v3a-combined is the new Hard AI**, 26.79% vs 3x v3a-search2 (643/2400, LB 25.06%), 50.25% vs heuristics, p95 33.8 ms.
- [x] Laptop then PC: `tasks/23_rl_v6.md` (name `rl_v6`). Expert iteration (search distillation) + VP-margin head. Laptop part a151e31. PC run v6a finished 2026-12-22: 144 generations, 3 accepted (7, 18, 91). Gen 91 **passed** its independent confirmation: 27.13% vs 3x v3a-combined (651/2400, LB 25.38%), 49.50% vs heuristics. Installed as `checkpoints/v6a/best.pt`.
- [x] Laptop: `tasks/24_next_brief.md` (name `next24`, wrote `tasks/25_rollout_finish.md`). Done (9f44c06..1d192fa): rollout_12 25.42% vs 3x v3a-combined (LB 23.72%), 50.88% vs heuristics, p95 111 ms; kept behind flag.
- [x] Laptop: `tasks/27_next_brief.md` (name `next27`, wrote `tasks/28_rival_opening.md`). Done (4b1653a..3a346f1): rival_blend 26.54% vs 3x v3a-combined (637/2400, LB 24.81%, needed 642), 49.33% vs heuristics, p95 29.07 ms; kept behind flag.
- [x] Laptop: `tasks/26_play_app.md` (name `play_app`). Done (fa23789..89c245f): guided tutorial, rules sheet, hot-seat, profile/rating, settings, `python -m catan.server --open`.
- [x] Laptop: `tasks/29_portable_app.md` (name `portable_app`). Done (e8757f5..71db397): numpy Hard AI (453/453 parity), server fallback torch > portable > Medium, 66.7 MiB PyInstaller folder `packaging/build.py`, installable web app with offline page.
- [x] Laptop: `tasks/30_next_brief.md` (name `next30`, wrote `tasks/31_distilled_rival.md`). Done (3c64972..82208f3): distilled_blend 24.96% vs 3x v3a-combined (599/2400, LB 23.27%), 51.00% vs heuristics, p95 36.85 ms; kept behind flag.
- [x] Laptop: `tasks/31_game_feel.md` (name `game_feel`). Done (390ad48..98ff4f6): ordered turn events, Full/Quick/Off playback, Web Audio sounds, end-of-game recap with key moments.
- [x] Laptop: `tasks/32_next_brief.md` (name `next32`, wrote `tasks/33_robber_pressure.md`). Done (e1b4592..4936476): loss analysis ranked robber tile choice first; robber tile rule 26.13% vs 3x v3a-combined (627/2400, LB 24.41%, needed 642), 50.00% vs heuristics, p95 31.2 ms; kept behind flag.
- [x] Laptop: `tasks/34_access_mobile.md` (name `access_mobile`). Keyboard play, screen-reader announcements, colour-blind/high-contrast/text size, phone portrait layout, axe-core clean. Done (45623f1..fc91eab): keyboard board play, live-region announcements, colour-blind/high-contrast/text size, pinch zoom, phone layout, axe clean on 4 screens x 2 configs, bundle +4.5%.
- [x] Laptop: `tasks/35_next_brief.md` (name `next35`, wrote `tasks/36_joint_search.md`). Done (ae603f8..8be77d8): joint knob screen found no finalist +2 pts; frozen fast_pair 25.54% vs 3x v3a-combined (613/2400, LB 23.84%, needed 642), 49.88% vs heuristics, p95 33.3 ms; kept behind flag.
- [x] Laptop: `tasks/37_puzzles.md` (name `puzzles`). Done (6b8f23e..bd5c2f7): 153 positions in 6 themes, daily set of 5, win-chance reveal with explanations, streak and rating, bundle +3.2%.
- [ ] Laptop then PC: `tasks/38_rl_v7.md` (name `rl_v7`). Laptop part done (0e0dd2a..496c16f). PC run v7a started 2026-12-22 02:12 laptop time (20 h, log `runs\v7a\train.log`, launcher `runs\run-v7a.cmd`, resumes if rerun); ends ~22:15 (PC clock is 1 h ahead). Its built-in confirmation is only vs v3a-combined: before installing, add the selective negotiator and play it 2400+ games vs 3x v6a-trader (the current Hard AI) with trades on, on fresh seeds.
- [x] Laptop: `tasks/39_trade_search.md` (name `trade_search`). Done (f7d9fd6..843a490): **passed**, 30.33% vs 3x current Hard with trades on (728/2400, LB 28.53%), 56.08% vs heuristics (current Hard 51.63%), p95 20.4 ms. Saved as `checkpoints/v3a-trader/best.pt`; the app does not use the negotiator yet.
- [x] Laptop: `tasks/40_serve_trader.md` (name `serve_trader`). Done (dcb5493..53b6c0a): **v6a-trader is the new Hard AI**, 26.54% vs 3x v3a-trader (1274/4800, LB 25.31%), 54.08% vs heuristics (v3a-trader 54.17%). Server, coach, portable bot and Windows build now follow `HARD_ORDER` in `catan/rl/trader_install_config.py`; file dates no longer matter. To install a new Hard AI, put its name first there.
- [ ] Laptop then PC: `tasks/41_rl_v8.md` (name `rl_v8`). Tune negotiator and planner settings by paired self-play (SPSA) with trades on. Laptop part running; start it on the PC when v7a ends.
- [ ] NEVER STOP (standing order from the user). After v5, keep iterating until the user is back, with one Astra task at a time on
      the laptop and one training run at a time on the PC, both always busy:
  - **Next brief:** Astra writes the next improvement brief itself. Give it the latest numbers and this list, and have it write
    `tasks/NN_<name>.md` before running it.
  - **Plateaus:** a plateau, or a run that doesn't beat the champion, is not a reason to stop. It means change the approach, then try again.
  - **Ideas to rotate through:**
    - new search methods within the latency limits
    - a bigger or different network
    - more and varied self-play opponents
    - better value targets (for example, VP margin)
    - an opening book
    - endgame tactics
    - trade negotiation policy
    - learning from human-style bots
    - longer training
    - hyperparameter sweeps
    - fixing weaknesses found by the gauntlet
  - **Champion:** always gate new models against the current champion, and install only measured improvements.

## Log
- 2026-12-19: autopilot set up. v3a-plus is the Hard AI (27.5% vs 3×v3a, 41.7% vs heuristics, 2400 fresh games each).
- 2026-12-19 06:47: bot_styles agent died at 03:32 with its launching session. The launcher now uses Task Scheduler. Resumed it. v4b: 57 generations, 1 accepted (gen 1), later gates 573-611/2400 (642 needed).
- 2026-12-19 ~07:00: Codex reset. Running 3 agents in parallel: bot_styles, ui_polish, search_v2. trading waits for bot_styles and ui_polish, since it shares bots/, web/ and server/.
- 2026-12-19 ~08:00: bot_styles, ui_polish, search_v2 DONE; 192/193 tests pass (only failure: checkpoints/v3a-search2 left unreadable by the Codex sandbox ACL). Committed as 3 commits and pushed. search_v2 resumed to fix the ACL and make checkpoint() skip unreadable files; trading launched. v4b: gen 87, 1 accepted, gates 583-619/2400.
- 2026-12-19 21:05: trading DONE, 210/210 tests pass, committed as 3 commits and pushed. Wrote tasks/14_rl_v5.md and launched rl_v5 (laptop build + smoke test; PC run next). v4b: gen 238, still 1 accepted, gates 582-605/2400; finishes ~01:30.
- 2026-12-20 09:20: rl_v5 laptop part DONE, 216/216 tests pass, committed as 3 commits and pushed. v4b finished (285 gens, 1 accepted, confirm 27.6% vs v3a / 39.6% vs heuristics): not installed. Deployed to PC, copied v3a-plus/v3a-search2 checkpoints, started v5a (20 h). Launched Astra `next16` (tasks/16_next_brief.md: writes tasks/17_*.md, laptop-only improvement gated vs v3a-search2).
- 2026-12-20 21:05: next16 DONE (task 17 balanced opening: 25.9% vs 3x v3a-search2, LB 24.2% < 25%, 48.5% vs heuristics; kept behind flag, champion unchanged). 226/226 tests, committed as 3 commits. Launched Astra next18 (tasks/18_next_brief.md: endgame tactics). v5a: gen 109, 1 accepted, gates ~614/2400 vs champion.
- 2026-12-20 23:30: next18 (endgame tactics) committed (13ccf1d..46fde64): 26.04% vs 3x v3a-search2 (LB 24.3%), 49.9% vs heuristics; kept behind flag. 242/242 tests. The user lifted the Claude limit. Autopilot now runs every 3 h with Codex weekly pacing (user approved). Launched next20 (combine and tune near-misses, tasks/20_next_brief.md) and coach_ui (coach mode, win-chance graph, replays, difficulty ladder, tasks/22_coach_ui.md) in parallel.
- 2026-12-21 00:20: coach_ui DONE, 266/266 tests, committed as 3 commits (9d510cb..32943f3). v5a: gen 135/~20 h, 1 accepted (gen 35), gates 590-608/2400 vs champion; ends ~05:00. Codex week 16% used at 16% elapsed (on pace, 2 agents). Wrote tasks/23_rl_v6.md (expert iteration for the next PC run) and launched rl_v6 next to next20.
- 2026-12-21 03:07: next20 and rl_v6 DONE, 277/277 tests, committed as 3 commits (bf229d1..a151e31) and pushed. New Hard AI v3a-combined: 26.79% vs 3x v3a-search2 (LB 25.06%), 50.25% vs heuristics, p95 33.8 ms. v5a: gen 161, still 1 accepted (gen 35), gates 592-627/2400; ends ~05:30, then v6a. Codex week 20% used at 18% elapsed (on pace, 2 agents). Launched next24 (rollout opponents' win search, tasks/24) and play_app (tutorial, hot-seat, stats, settings, tasks/26).
- 2026-12-21 07:15: next24 and play_app DONE, 300/300 tests, committed as 6 commits (9f44c06..89c245f). next24 rollout win search 25.42% vs 3x v3a-combined (LB 23.72%), p95 111 ms: champion kept. v5a finished: 176 gens, 1 accepted, confirm 26.0% (LB 24.3%): not installed. Deployed HEAD + v3a-combined to PC, started v6a (expert iteration, 20 h). Codex week 27% used at 20% elapsed (on pace, 2 agents). Launched next27 (opening rival replies, tasks/27) and portable_app (tasks/29). Status script now counts v6 runner processes.
- 2026-12-21 09:10: next27 and portable_app DONE, 317/317 tests, committed as 6 commits (4b1653a..71db397) and pushed. next27 rival_blend 26.54% vs 3x v3a-combined (LB 24.81%, 5 wins short): champion kept. Portable app: numpy Hard AI, 66.7 MiB Windows folder, installable web app. v6a: gen 21, 2 accepted (gens 7, 18), latest gates 573-578/2400. Codex week 34% used at 21% elapsed (12 pts ahead, under 15: 2 agents). Launched next30 (distilled rival setup policy, tasks/30) and game_feel (animations, sound, recap, tasks/31).
- 2026-12-21 12:10: next30 and game_feel DONE, 331/331 tests (1 skipped), committed as 6 commits (3c64972..98ff4f6) and pushed. next30 distilled_blend 24.96% vs 3x v3a-combined (LB 23.27%): champion kept, 4th opening near-miss in a row. game_feel: turn playback, sounds, recap. v6a: gen 43, 2 accepted (gens 7, 18), gates 577-630/2400. Codex week 44% used at 23% elapsed (21 pts ahead: 1 agent). Launched next32 (loss analysis, fix biggest mid/late-game weakness, tasks/32).
- 2026-12-21 15:05: next32 DONE, 344/344 tests (1 skipped), committed as 3 commits (e1b4592..4936476). Robber tile rule 26.13% vs 3x v3a-combined (LB 24.41%, 15 wins short): champion kept. v6a: gen 64, 2 accepted (gens 7, 18), gates 561-635/2400. Codex week 49% used at 25% elapsed (24 pts ahead: 1 agent). Launched access_mobile (keyboard, screen reader, colour-blind, phone layout, tasks/34). Progress update already sent by the 12:10 run.
- 2026-12-21 18:05: access_mobile DONE, 351/351 tests (1 skipped), committed as 3 commits (45623f1..fc91eab); screenshots checked. v6a: gen 86, still 2 accepted (gens 7, 18), gates 571-608/2400; ends ~03:30. Codex week 55% used at 27% elapsed (28 pts ahead: 1 agent). Wrote tasks/35_next_brief.md and launched next35 (joint search-knob tuning, since 5 single-rule changes missed the gate).
- 2026-12-21 21:15: next35 DONE, 364/364 tests (1 skipped), committed as 3 commits (ae603f8..8be77d8). Joint knob tuning: fast_pair 25.54% vs 3x v3a-combined (LB 23.84%, 29 wins short): champion kept, 6th near-miss. v6a: gen 108, 3 accepted, gates 565-611/2400; ends ~03:30. Codex week 58% used at 29% elapsed (29 pts ahead: 1 agent). Launched puzzles (daily puzzle mode, tasks/37). No phone update (sent by the 12:10 run).
- 2026-12-22 00:20: puzzles DONE, committed as 3 commits (6b8f23e..bd5c2f7) and pushed. The first test run failed at collection (two files named test_browser.py); renamed the new one to test_puzzle_browser.py, then 372/372 tests (1 skipped). v6a: gen 130, 3 accepted (gens 7, 18, 91), which is about what chance gives in 129 gates; gates since gen 91 are 556-628/2400. Training takes 7 s of each 490 s generation and the gate 344 s. Ends ~02:15 laptop time. Codex week 66% used at 30% elapsed (36 pts ahead: 1 agent). Wrote tasks/38_rl_v7.md, copied v6a replay data to runs/v7-data and launched rl_v7 (next PC run). No phone update (sent by the 2026-12-21 12:10 run).
- 2026-12-22 01:20 (weekly-reset run): nothing had died; the usage limit stopped no work. rl_v7 laptop part DONE, 377/377 tests (1 skipped), committed as 3 commits (0e0dd2a..496c16f) and pushed. Offline-distilled net: 610/2400 = 25.42% vs 3x v3a-combined (LB 23.72%), parity, although policy top-1 agreement rose from 54% to 74%; so better imitation alone gives no measurable strength. v6a: gen 137, 3 accepted (gens 7, 18, 91), gates since gen 131 574-622/2400; ends ~02:00. Deployed HEAD to the PC, checked v7 training on CUDA (48 steps, resume and export ok) and queued the v6a confirmation + v7a handover. Codex week 69% used at 31% elapsed (38 pts ahead: 1 agent). Wrote tasks/39_trade_search.md and launched trade_search. No phone update (sent by the 2026-12-21 12:10 run).
- 2026-12-22 03:10: trade_search DONE, 386/386 tests (1 skipped), committed as 3 commits (f7d9fd6..843a490) and pushed. First gate passes since v3a-combined, two at once: the search negotiator (30.33% vs 3x current Hard with trades on, LB 28.53%) and v6a gen 91 (27.13% vs 3x v3a-combined, LB 25.38%, 49.50% vs heuristics). Installed v6a; the server picks the newest best.pt, so v6a (still with heuristic trading) is now the Hard AI on the laptop, and the Windows build still has v3a-combined. v7a: gen 17, checks vs v3a-combined 299/1200 and 306/1200, no rollback, ends ~22:15. Codex week 72% used at 32% elapsed (40 pts ahead: 1 agent). Launched serve_trader (combine both wins, wire them into the app, tasks/40). No phone update (sent by the 2026-12-21 12:10 run).
- 2026-12-22 06:10: serve_trader DONE, 396/396 tests (1 skipped), committed as 3 commits (dcb5493..53b6c0a) and pushed. New Hard AI v6a-trader (v6a weights + search negotiator): 26.54% vs 3x v3a-trader (1274/4800, LB 25.31%), 54.08% vs heuristics; the app now negotiates with search. The new 66.9 MiB Windows build is in `runs/serve-trader-40/dist/Tidehold/`; `dist/Tidehold` is still the older one. v7a: gen 73, nine checks total 2698/10800 = 24.98% vs 3x v3a-combined (parity), no rollback, ends ~22:15. Codex week 77% used at 34% elapsed (43 pts ahead: 1 agent). Launched rl_v8 (self-play tuning of the trading AI for the next PC run, tasks/41). No phone update (sent by the 2026-12-21 12:10 run).
