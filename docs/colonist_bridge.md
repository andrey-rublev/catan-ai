# Private player bridge

**Experimental.** The local panel, recorded positions and offline browser loop have been tested. A guest solo attempt stopped at a Cloudflare check before a game started. No live match result or live desync rate is available. Treat the first authorized game as an integration test.

[Colonist’s terms](https://colonist.io/terms) restrict scraping, use of internal interfaces outside the standard UI and use of game data for AI development. Colonist also [reports bans for bots](https://blog.colonist.io/cheat-bots-in-colonist/). Get written authorization from Colonist before live use. A private room and unanimous consent from friends are also necessary. Never use matchmaking, public games, ranked games or someone else’s invitation.

## Start on Windows

From the checkout in PowerShell with a Python 3.11+ virtual environment and Node installed, run

```powershell
.venv\Scripts\python.exe -m pip install -e ".[bridge]"
.venv\Scripts\python.exe -m playwright install chromium
Set-Location web
npm.cmd ci
npm.cmd run build
Set-Location ..
.venv\Scripts\python.exe -m catan.server
```

Open [Player bridge](http://localhost:8000/bridge) on this PC. Use one server worker bound to loopback. The bridge API checks the client address, Host, Origin and a custom request header. Never expose it through a proxy or port forward. All local users with access to these ports can potentially see or control the browsers. Closing the panel leaves players running. Stop each player before shutting down the server.

## Where it plays

**Own browser window** runs headed Playwright Chromium on Windows. Each display name reuses its own profile under `runs/bridge/profiles/<name>`. **Bot’s screen** brings the tab forward.

**Hidden screen (WSL)** leaves the desktop and mouse available. The panel defaults to the first available hidden screen after setup succeeds. Choose a different free screen for each simultaneous player. WSL profiles live on the Ubuntu filesystem under `~/.local/share/catan-bridge/screen-N`. Reuse the same screen to keep a session, and check which identity is signed in before reassigning a screen.

1. In **Hidden screen setup**, install WSL and Ubuntu if missing. Finish the prompts in the visible terminal, restart Windows if requested, initialize the Ubuntu user and select **Refresh**.
2. Select **Set up Ubuntu** and enter your Ubuntu password only at the terminal prompt. These buttons open the first two commands below. The bridge never asks for or saves a password.
3. Refresh after installation. The third command is the readiness test. Run the last command with the appropriate number to stop a leftover desktop.

```powershell
wsl --install -d Ubuntu
wsl -d Ubuntu -e bash scripts/wsl_setup.sh
wsl -d Ubuntu -e bash scripts/wsl_screen.sh --check
wsl -d Ubuntu -e bash scripts/wsl_screen.sh --screen 1 --stop
```

Setup targets x86-64 Ubuntu with a Python version supported by the pinned wheels. It installs Xvfb, openbox, Google Chrome, x11vnc, websockify, noVNC, fonts and an editable checkout in `~/catan-bridge-venv`. The direct dependency pins in `scripts/wsl-constraints.txt` follow the Windows venv with CPU-only PyTorch on Linux. Windows runs inference and Playwright. It connects to Chrome over localhost CDP. The checkout is accessible in WSL at `/mnt/c/Users/nikhi/Downloads/GitHub/catan-ai` on this machine. No checkpoint copies are needed.

| Screen | Display | VNC | Bot’s screen | CDP |
|---|---|---|---|---|
| 1 | :91 | 5901 | [Open 6081](http://localhost:6081/vnc.html?autoconnect=1&resize=scale) | 9221 |
| 2 | :92 | 5902 | [Open 6082](http://localhost:6082/vnc.html?autoconnect=1&resize=scale) | 9222 |
| 3 | :93 | 5903 | [Open 6083](http://localhost:6083/vnc.html?autoconnect=1&resize=scale) | 9223 |

X11 TCP listening is disabled. VNC, the viewer and Chrome debugging use loopback. Keep WSL localhost forwarding enabled and these ports free, including when running other virtual desktops. The screen supervisor uses a lock per display, marks children for crash cleanup and exits when the Windows pipe closes. Its log is in `~/.local/state/catan-bridge/N/screen.log`. To test a display alone, run `wsl -d Ubuntu -e bash scripts/wsl_screen.sh --screen 1` in a terminal, open the viewer, then press Enter to stop it.

## First authorized live test

1. Host a new English-language **Private Game** with the standard Base map, 10 points, discard limit 7, normal robber and four total seats. Allow a generous turn timer. Leave the host in the lobby.
2. Enter the copied `https://colonist.io/#CODE` link or bare alphanumeric code, a unique profile name, model, screen and think delay. Use **Approve each move** for the first test. Confirm everyone agreed and select **Start player**. Repeat with a different profile and screen for another AI.
3. Open **Bot’s screen**. If login, a challenge or a guest prompt appears, handle it yourself there and select **Resume**. If needed, join the exact supplied room by hand on that tab. The bridge never creates accounts, logs in, completes human checks, queues for games or starts a room. The panel name is also used for an editable guest name when available. A signed-in site identity is unchanged.
4. Verify the names and wait for **In lobby** before starting. The adapter requires the invitation and selected Private Game setting in the lobby. A link alone cannot prove privacy. The browser must open the invitation to inspect the lobby. If verification fails, stop and inspect the invite and settings. Joining directly into a running game is unsupported.
5. Compare the prompt, seat, hand and VP to the browser. Approve the first settlement and road individually. Confirm the log reports each placement. **Pause** suspends actions while the page remains open for manual play. **Review moves** returns to individual approval. Suggestions expire on a position change. **Switch to auto** keeps the configured delay. The site timer continues while paused.
6. If the log reports missing confirmation, check the board before resuming. The bridge asks for a new snapshot after six seconds, then pauses in review mode if still unconfirmed. Stop on unexpected actions, wrong seat, unsupported map, missing socket data or a changed client. Keep local logs private.

## Coverage and limits

- The newest modified trusted `checkpoints/**/best.pt` uses the existing NeuralBot loader including embedded search. A specific local checkpoint and Medium are available. Two or three seats use Medium with a warning. Unsupported seat counts, expansions and custom boards are outside the engine’s capabilities.
- `catan/bridge/colonist.py` contains the client-specific code. It decodes MessagePack or JSON game frames, applies partial changes and maps axial coordinates and edge midpoints to the engine. It uses the seat’s cards, public counts, bank, buildings, roads, used cards and awards. The v3 sampler reconstructs missing hands from public constraints. It does not maintain a full probabilistic history of trades and steals.
- Raw game fields are saved as replayable JSON lines under `runs/bridge/logs/` with hidden arrays replaced by card backs. Chat, login traffic, unrelated sockets and unknown fields are excluded. These are filtered frames, not packet captures. Profiles and logs are git-ignored and may contain sensitive local data.
- The adapter calls the client’s game sender for setup, dice, construction, development cards, robber and victim selection, grouped discards, maritime trades and ending turns. Player offers are declined through a recognized decline button. Unrecognized offers are left unanswered. There is no automatic acceptance. The socket host, private room selectors, client sender, prompts and confirmation logic may change.
- The protocol reference and two scrubbed opening fixtures come from [alpha-catan](https://github.com/lcmchris/alpha-catan/tree/master), whose [recordings](https://github.com/lcmchris/alpha-catan/tree/master/test/fixtures) are covered by the accompanying MIT license in `tests/colonist_bridge/fixtures/LICENSE`. The reference describes an August 2026 client. `guest.json` records the December guest UI check from this checkout. No challenge frames were retained.

## Verification

```powershell
.venv\Scripts\python.exe -m pip install -e ".[bridge,test]"
.venv\Scripts\python.exe -m pytest -q tests/colonist_bridge
.venv\Scripts\python.exe -m pytest -q
```

Build the UI first for full browser coverage. Without a build the harness drives the API directly. The browser test needs Playwright Chromium. The model test needs a local best checkpoint. The harness uses a loopback page and socket, a recorded two-seat opening and synthetic replies to the chosen moves. It exercises pause, approval, trade decline, automatic play, confirmations and stop. Playwright screenshots covered desktop, tablet and mobile. An offline four-seat engine match on a recorded board used synthetic seat observations and the v3a model against three Medium players. The model made 56 decisions and seat 4 won on turn 76.

The live private-room join, sender binding, trade UI, client updates, login persistence and complete live match remain unverified. WSL enumeration returned access denied in the development sandbox and the approval request failed. Setup detection, commands and ports were tested with mocks. Shell syntax and CRLF handling were checked with Git Bash. Ubuntu package installation, actual X11 isolation, VNC, CDP forwarding, simultaneous desktops and shutdown recovery still need a Windows/Ubuntu test.
