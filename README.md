# Catan AI

[![Tests](https://github.com/andrey-rublev/catan-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/andrey-rublev/catan-ai/actions/workflows/tests.yml)
[![Release](https://img.shields.io/github/v/release/andrey-rublev/catan-ai)](https://github.com/andrey-rublev/catan-ai/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

A Catan-style board game for Windows, with an AI that learned to play it from its own games. It builds, plans whole turns, bargains with you and the other players, and only ever knows what a player in its seat could know. One Hard AI against three rule-based bots wins **70%** of its games, where an equal player would win 25%.

![A game against three AIs: an offer, the dice, cards flying to their owners, a new city and a trade with the bank](docs/img/demo/game.gif)

**[Watch the AIs play a whole game in your browser](https://andrey-rublev.github.io/catan-ai/)**, with nothing to install.

## Get it

**[Download Catan-AI-Setup.exe](https://github.com/andrey-rublev/catan-ai/releases/latest/download/Catan-AI-Setup.exe)** and run it. It needs Windows 10 or 11 with Edge or Chrome, and no administrator, Python or account. It plays offline.

Windows may warn that it doesn't recognise the installer, as it isn't signed: choose **More info**, then **Run anyway**.

## Play

Open **Catan AI**, choose who sits at the table and press **Start game**. New to the game? **How to play** has the rules and a guided first game.

- **Opponents** from Easy to Expert, and five styles with habits of their own. Friends can take a seat on the same screen.
- **Other islands** with lakes, inner harbors and [hidden land to discover](docs/custom_maps.md), against the easier bots for now.
- **[Coach for a game on your screen](docs/screen_coach.md):** it shows your three best moves over the game and frames what to click. It never clicks itself. Only for games against bots, or when every player agreed.
- **Trades** with the bank, the harbors and the other players. The AIs make offers too, and you see the whole table while you decide.
- **A coach** that suggests moves with your estimated chance to win, while you play.
- **A recap** of every game: a win chance graph, the key moments, your costliest decisions and [how lucky the dice were](docs/dice_luck.md).
- **Puzzles** from real positions, with a daily set of five, [practice for starting settlements](docs/openings_practice.md) and your own mistakes to try again.
- **Leave any time.** Every move is saved, and unfinished games wait in the lobby.
- **For everyone:** full keyboard play, screen-reader announcements, colour-blind and high-contrast palettes, larger text, and animations you can turn off.

| The coach, choosing a first settlement | The recap after a game |
| --- | --- |
| ![Three suggested settlement sites with their estimated win chances](docs/img/demo/coach.jpg) | ![Costliest decisions, final scores and a win chance graph](docs/img/demo/recap.jpg) |

## How strong is it?

At a table of four equal players, each wins 25%. These matches had player trades on, and boards that no version had seen:

| One of | Against three of | Games won | Rate | 95% interval |
| --- | --- | ---: | ---: | ---: |
| Hard | Medium, the rule-based bot | 1,689 of 2,400 | 70.4% | 68.5-72.2% |
| Hard | the previous Hard | 1,356 of 4,800 | 28.3% | 27.0-29.5% |
| Expert | Hard | 5,168 of 20,000 | 25.8% | 25.3-26.3% |

So Expert is only a little stronger than Hard. Neither has been measured against people: if you play a few games, [tell us how it went](https://github.com/andrey-rublev/catan-ai/discussions).

## How it works

1. **A fast engine** plays the full base game, so that millions of games can be played in training ([engine](docs/engine.md)).
2. **One network suggests moves.** It started from the rule-based bot's games and went on with its own ([training](docs/rl.md)).
3. **A second network judges positions**: who is likely to win from here. It learned from games between Hard AIs, and then from a slower network that understands the shape of the board ([values](docs/serve_values.md), [the teacher](docs/board_values.md)).
4. **A search on top** plays out the most promising whole turns against guesses of the hidden cards, and looks for trades that the others would accept ([whole turns](docs/turn_plans.md), [trades](docs/offers.md)). Hard takes a few hundredths of a second for most decisions.
5. **A new version has to earn its place.** It replaces the current one only if it wins a match on unseen boards, by a rule written down before the first game ([the release gate](docs/release_gate.md)).

Everything that was tried is in [docs](docs), including the many ideas that didn't make it stronger.

## From a terminal

With Python 3.11 or newer and Node 24, on Windows:

```powershell
git clone https://github.com/andrey-rublev/catan-ai
cd catan-ai
py -m venv .venv
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe -m catan.get_model
npm.cmd --prefix web ci
npm.cmd --prefix web run build
.venv\Scripts\python.exe -m catan.desktop
```

`catan.get_model` downloads the trained networks, about 17 MB. Without them, Hard and Expert play as Medium. With Visual Studio's C++ tools, `.venv\Scripts\python.exe -m catan.rl.native` compiles the part that makes both think two to four times as fast. Both need it to search for their own trades.

| Folder | Contents | Start with |
| --- | --- | --- |
| `catan/engine/` | Rules, board, state and legal actions | [Engine](docs/engine.md) |
| `catan/bots/` | Random, rule-based and style bots | [Bots](docs/bots.md) |
| `catan/rl/` | Networks, self-play training, search and match gates | [Training](docs/rl.md) |
| `catan/server/` | Local server, coach, replays and puzzles | [Server and app](docs/ui.md) |
| `web/` | The app's page, in React | [Playing locally](docs/play_app.md) |
| `packaging/`, `installer/` | The Windows app and its installer | [Catan AI for Windows](docs/portable_app.md) |

## Contributing

Bug reports, games where the AI did something silly, and pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE), for the code, the artwork and the trained networks, which learned only from this project's own games. The fonts, Fraunces and Nunito Sans, are under the SIL Open Font License. The installed app comes with the licenses of everything in it.

This is a fan project. It isn't affiliated with or endorsed by CATAN GmbH or CATAN Studio, and has none of their artwork or rulebook text. CATAN is their trademark.
