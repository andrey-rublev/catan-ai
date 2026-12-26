# Tidehold

An original island-settling board game for two to four players, with a fast rules engine, a browser app and an AI that learned to play it from its own games.
The rules follow the standard base game of the Catan family. The code, artwork and wording are this project's own, and it is not affiliated with Catan.

![A game against three Hard AIs, with the coach open](docs/img/app_soak/mouse-turn.jpg)

## Play

You need Python 3.11 or newer and Node 24. In PowerShell, from this folder:

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe -m catan.server --open
```

The first start builds the web app, then opens <http://127.0.0.1:8000>. Keep the window open while you play; Ctrl+C stops the game.
New to it? Choose **Guided game** in the lobby.

**The trained networks are not in this repository.** Without one, a seat set to Hard plays as Medium, and the Players panel marks it as a fallback.
Everything else works. For Hard, put a trusted `best.pt` in `checkpoints/v11a-both/` and install PyTorch with
`.venv\Scripts\python.exe -m pip install -e ".[rl]"`. Hard needs all four seats. Expert plays from the same network and has the same needs.
With Visual Studio's C++ tools, `.venv\Scripts\python.exe -m catan.rl.native` makes both think two to four times as fast, with the same moves. Expert needs it to trade; without it, Expert plays as Hard.

A build for Windows that needs neither Python nor Node, with Hard included, can be made on a computer that has the network: see
[Tidehold for Windows](docs/portable_app.md).

## What is in the app

- **Opponents:** Easy, Medium, Hard, Expert and five styles with their own habits. Friends can join on the same screen or by invitation.
- **Trading** with the bank, harbors and other players, including the AI.
- **Coach:** suggested moves with estimated win chances while you play.
- **Game recap:** a win-chance graph, the key moments and your own costliest decisions. Finished games can be replayed.
- **Puzzles:** 153 positions in six themes, with a daily set of five.
- **Access:** full keyboard play, screen-reader announcements, colour-blind and high-contrast palettes, larger text and a phone layout.

| Puzzle answer | Game recap |
| --- | --- |
| ![A puzzle answer comparing three settlement sites](docs/img/puzzles/reveal-1440.jpg) | ![The recap after a game, with decisions and a win-chance graph](docs/img/game_review/recap-1440.jpg) |

## How strong is Hard?

At a table of four equal players each wins 25%. The current Hard AI, `v11a-both`, passed these matches on 2026-12-26:

| One Hard AI against | Games won | Rate | 95% interval |
| --- | ---: | ---: | ---: |
| three copies of the previous Hard AI | 1,323 of 4,800 | 27.6% | 26.3-28.8% |
| three Medium bots | 1,506 of 2,400 | 62.8% | 60.8-64.7% |

**Expert** is the same AI with a search for its own trade offers. One Expert against three Hard AIs won 736 of 2,400 games, 30.7%
(28.9-32.5%), with player trades on ([the match](docs/offers.md)). Without player trades it only compares whole turns for longer, which won no more than Hard.

Neither has been measured against people. One neural network suggests moves and a second, trained on games between Hard AIs, judges positions; a search on top of it compares whole turns and
negotiates trades. A new version is installed only if it beats the current one on boards neither has seen, by a rule fixed before the match.
[The value network](docs/serve_values.md) and [whole-turn plans](docs/turn_plans.md) describe the current version, and [the release gate](docs/release_gate.md) the rule.

## Develop

```powershell
.venv\Scripts\python.exe -m pip install -e ".[test]"
npm.cmd --prefix web ci
npm.cmd --prefix web run build
.venv\Scripts\python.exe -m pytest -q
```

Tests that need a trained network or a browser are skipped without one. For the browser tests, run
`.venv\Scripts\python.exe -m playwright install chromium` once.

| Folder | Contents | Start with |
| --- | --- | --- |
| `catan/engine/` | Rules, board, state and legal actions | [Engine](docs/engine.md) |
| `catan/bots/` | Random, heuristic and style bots | [Bots](docs/bots.md) |
| `catan/rl/` | Network, self-play training, search and match gates | [Training](docs/rl.md) |
| `catan/server/` | Local server, coach, replays and puzzles | [Server and app](docs/ui.md) |
| `web/` | The React app | [Playing locally](docs/play_app.md) |
| `packaging/` | The Windows build | [Tidehold for Windows](docs/portable_app.md) |
| `docs/` | One page per piece of work, including the experiments that failed | |
