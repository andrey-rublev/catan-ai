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
Everything else works. For Hard, put a trusted `best.pt` in `checkpoints/v11a-offers/` and install PyTorch with
`.venv\Scripts\python.exe -m pip install -e ".[rl]"`. Hard needs all four seats. Expert plays from the same network and has the same needs.
With Visual Studio's C++ tools, `.venv\Scripts\python.exe -m catan.rl.native` makes both think two to four times as fast. Both need it to search for their own trade offers; without it, Hard makes simpler offers and Expert plays as Hard.

On Windows, `.venv\Scripts\python.exe -m catan.desktop --shortcut` puts Tidehold on the desktop and in the Start menu, [in a window of its own](docs/desktop_app.md).

A build for Windows that needs neither Python nor Node, with Hard included, can be made on a computer that has the network: see
[Tidehold for Windows](docs/portable_app.md).

## What is in the app

- **Opponents:** Easy, Medium, Hard, Expert and five styles with their own habits. Friends can join on the same screen or by invitation.
- **Trading** with the bank, harbors and other players, including the AI.
- **Coach:** suggested moves with estimated win chances while you play.
- **Take back** a build or a bank trade when you play alone against the AI ([what counts](docs/take_back.md)).
- **Continue later:** every move is saved, and the lobby [continues games you left](docs/unfinished.md), even after a restart.
- **Game recap:** a win-chance graph, the key moments, [how lucky the dice were](docs/dice_luck.md) and your own costliest decisions. Finished games can be replayed, and [their islands played again](docs/play_island.md).
- **Puzzles:** 153 positions in six themes, with a daily set of five, and [endless practice](docs/openings_practice.md) for starting settlements.
- **Access:** full keyboard play, screen-reader announcements, colour-blind and high-contrast palettes, larger text and a phone layout.

| Puzzle answer | Game recap |
| --- | --- |
| ![A puzzle answer comparing three settlement sites](docs/img/puzzles/reveal-1440.jpg) | ![The recap after a game, with decisions and a win-chance graph](docs/img/game_review/recap-1440.jpg) |

## How strong is Hard?

At a table of four equal players each wins 25%. The current Hard AI, `v11a-offers`, passed these matches on 2026-12-26:

| One Hard AI against | Games won | Rate | 95% interval |
| --- | ---: | ---: | ---: |
| three copies of the previous Hard AI | 1,359 of 4,800 | 28.3% | 27.1-29.6% |
| three Medium bots | 1,646 of 2,400 | 68.6% | 66.7-70.4% |

Both matches had player trades on. Its gain over the previous Hard comes from trading: it [searches for its own offers](docs/offers2.md) and learns during a game how each rival answers.

**Expert** is the same AI with a slower and wider search for offers. One Expert against three copies of the current Hard AI won 679 of 2,400 games, 28.3%
(26.5-30.1%) ([the match](docs/offers.md)). Without player trades it only compares whole turns for longer, which won no more than Hard.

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
