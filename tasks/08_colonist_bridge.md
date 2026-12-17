# Task: colonist_bridge

Read `AGENTS.md`, `docs/engine.md`, `docs/rl_v3.md` and `docs/ui.md` first.
You own `catan/bridge/`, `tests/colonist_bridge/` and `docs/colonist_bridge.md`. You may make additive changes in
`web/` (a new page/route and components; don't break the existing lobby or game) and `catan/server/` (new routes only).
Don't change the engine, bots or rl code. Record new dependencies in `pyproject.toml` (an optional extra such as `[bridge]`).

## Goal
The owner wants to play **private online games on colonist.io with friends against our trained AI**. Build:

1. A **local control panel** in the existing web app (for example a `/bridge` page served by the same FastAPI server at
   localhost). There the owner can:
   - Start or stop one or more AI players. Each gets a display name, a model (default: newest `checkpoints/**/best.pt`
     with its embedded search settings; Medium heuristic as an alternative) and a per-move "think delay"
     so it doesn't act instantly.
   - Paste a colonist.io **room link or code** for the AI to join, and see its live status: connecting, in lobby, waiting,
     playing (turn, VP, hand), finished, error, with a readable event log and the last decisions.
   - Pause, resume and take over: show the AI's suggested move for the owner to approve, or "auto".
   - Open the AI's browser window, so the owner can see exactly what it does.
   It should match the quality of the existing Tidehold UI: accessible, keyboard-navigable and responsive.
2. A **bridge** (`catan/bridge/`) that drives a real browser with Playwright (headed by default, with a persistent profile
   directory under `runs/bridge/profiles/<name>`, git-ignored), joins the given room and plays.

## Hard constraints
- **Never** create accounts, log in, solve or bypass CAPTCHAs or bot checks, or evade detection. If colonist shows a
  login or a challenge, the bridge pauses and the panel tells the owner to complete it manually in the AI's browser window
  (the persistent profile then keeps the session). The bridge joins only rooms the owner gives it. No matchmaking or ranked
  play: refuse links that aren't a private/custom room.
- The model only sees what that seat could see: its own hand plus public information. Never read other players' hidden
  cards, even if the client happens to expose them.
- Network use during development: you may open colonist.io pages, and play solo games against colonist's own
  built-in bots as a guest, if that's possible without an account. This is to learn the client's message protocol
  and DOM. Keep traffic light. Don't touch other people's games.

## Bridge design
- **Observation**: prefer reading the game's WebSocket messages (Playwright `page.on("websocket")` frame events; decode
  JSON/msgpack as needed) over scraping the DOM. Use the DOM where it's simpler. Build a `ColonistState` → our engine
  mapping: board tiles/numbers/ports, mapped to our board's tile/vertex/edge ids, possibly with rotation or reflection;
  buildings, roads, robber, phase, turn, dice, own hand and dev cards, opponents' card counts, played knights, longest
  road / largest army, bank.
  Hidden opponent resources: track them from public events where possible, otherwise sample them consistently with
  the counts (the v3 search already determinizes hidden info; reuse it).
- **Acting**: map our action ids to colonist actions: setup placements, roll, build road/settlement/city, buy/play dev
  cards (knight, road building, year of plenty, monopoly), robber move + steal target, discard, bank/harbor trades,
  end turn. Send them the way the real client does: click the UI, or send the same messages the client would.
  Verify each action took effect and recover on desync by re-reading the state.
- **Player trades** (our engine has none): decline incoming offers by default. Optionally, a simple rule accepts offers
  that the value net rates as positive for us; it's configurable and documented.
- **Seat count**: the trained model is four-player only. If the room doesn't have four players, the panel warns, and the bot
  falls back to the heuristic bot when the model can't be used.
- Isolate everything colonist-specific (selectors, message codes, coordinate tables) in one module with a version note, so
  a colonist update is a one-file fix. Log raw frames to `runs/bridge/logs/` (git-ignored) to debug desyncs.

## Testing
- Unit tests in `tests/colonist_bridge/` use **recorded fixtures**: save a few real captured frame sequences from your
  solo exploration, with names scrubbed, under `tests/colonist_bridge/fixtures/`. Cover board mapping (every tile,
  number and port lines up; all 54 vertices and 72 edges map one to one), state reconstruction, action translation
  round-trips, hidden-info isolation, and trade-decline behaviour.
- A fake-colonist harness: a small local page or server that replays fixtures and accepts actions. It lets the whole
  control panel → bridge → browser loop run in CI without the internet.
- If you can play solo vs colonist bots as a guest, run at least one full game end to end with our model, and report
  the result and any desyncs in the docs. If you can't (login wall, challenge, etc.), say so plainly, and list exactly what
  the owner needs to do for the first live test.
- Review the control panel visually with Playwright at desktop and mobile widths, and fix what you see.

## Docs
`docs/colonist_bridge.md` covers: how to install (`pip install -e ".[bridge]"`, `playwright install chromium`), start the server, open
the panel, add an AI and paste a room link, and the first-run login/challenge flow. Also cover what's supported and what isn't, the
known risks (colonist client updates; colonist's terms of service may not allow automated players, so use only in
private rooms with friends who agree), and what was and wasn't verified live.
