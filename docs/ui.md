# Tidehold

The FastAPI server hosts a React and SVG island game for two to four seats. Run commands from the repository root in PowerShell with Python 3.11+ and Node 24.

## Installation and production

Use the repository virtual environment. If it does not exist, create it with `py -3.13 -m venv .venv` first.

```powershell
.venv\Scripts\python.exe -m pip install -e ".[test]"
Set-Location web
npm.cmd ci
npm.cmd run build
Set-Location ..
.venv\Scripts\python.exe -m catan.server
```

Open http://localhost:8000. Build before starting the server so it finds `web/dist`. For a trusted LAN, run `.venv\Scripts\python.exe -m uvicorn catan.server:app --host 0.0.0.0 --port 8000` and open the host's LAN address before copying invitations. Use a single worker. The in-memory game directory is process-local. Use HTTPS and access controls before exposing the service outside a trusted network.

## Development

Start the Python server as above. In another terminal run `cd web` and `npm.cmd run dev`. Open the Vite address (normally http://localhost:5173). Vite proxies HTTP and WebSocket requests under `/api` to port 8000.

## Playing

- Select a color by clicking its pawn, and choose **You** on the row that should take your turn. Other seats can be Easy (random), Medium (heuristic), Hard (neural), Expert (Hard with a [search for its own trade offers](offers.md)), local humans or invited friends. Choose **Watch AI** for a paused all-bot game.
- **Local human** uses a pass screen on a shared device. Its browser holds all local seat tokens. For separate devices choose **Invite friend** and share that seat's one-use link or code. Reopen **Invitations** to copy a pending code. Bookmark the game page to return in the same browser profile. Refresh reconnects automatically. Clearing site storage loses the seat.
- Select highlighted corners and roads directly, or tab to one and press Enter or Space. Once setup ends, roll and use the enabled build costs as buttons. The game log and card gains are public. Development cards and resources are private.
- For trained AI install `.[rl,test]`, choose four seats and set a player to Hard. Automatic mode loads the first usable model in `HARD_ORDER` (`catan/rl/trader_install_config.py`). The model menu also lets you choose a specific trusted file such as `checkpoints/rl-smoke/latest.pt`. The current model requires four seats. Missing or incompatible models fall back to Medium, indicated in the roster. Missing baseline modules use built-in policies.

## API and storage

`POST /api/games` accepts, for example, `{"seats":["human","heuristic","random","neural"],"seed":42,"separate_red":true,"delay_ms":1000}`. A supplied board seed controls only the map. Optional `checkpoint` is a local .pt path inside checkpoints. Optional `remote` lists zero-based human seats to reserve. The response includes the game ID and maps from private tokens and invitation keys to seats. Exchange `{"code":"ID-KEY"}` at `POST /api/join` once for a seat token.

Connect to `/api/games/{id}` by WebSocket and send `{"token":"..."}` first. Only the acting human receives legal actions. Submit `{"action":77,"rev":0}` using the latest frame's revision and a listed ID. A spectator token accepts `{"control":"play"}`, pause, step or `{"delay_ms":500}`. Bots pause when no browsers are connected.

For automatic restart recovery, set `$env:TIDEHOLD_SAVES = "$PWD\runs\tidehold"` before launch. Protect this directory. JSON files contain seat tokens, private randomness and action histories. Startup replays saves with the same engine version. Future bot choices may vary. Leave the variable unset for in-memory play only.

## Verification

Run `.venv\Scripts\python.exe -m pytest -q` for the full suite or append `tests/ui` for API checks. These include a complete game driven by random legal human moves, private-view isolation, token validation, remote joins, reconnect, JSON recovery and spectator controls.

With the production server running, use `npm.cmd run review` from `web`. The Playwright script uses Chromium or an installed Windows Chrome or Edge. Install Chromium with `npx.cmd playwright install chromium` if needed. Set `$env:SITE = "http://127.0.0.1:5173/"` to review Vite instead. Set `$env:MODEL = "checkpoints/rl-smoke/latest.pt"` to include a local four-seat neural opponent. Screenshots go to `web/.review/`.

Visually verified in Playwright with Chrome. Reviewed the lobby at 1440, 768 and 390 pixels wide, placement at 1440 and gameplay at 1280 and 768. The engine supplies a roll total, so the animated faces show a matching pair. Gain indicators report public card counts. No private card identities appear in the shared log.
