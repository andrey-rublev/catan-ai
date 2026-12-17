# Addendum to colonist_bridge: play on a hidden screen in WSL

You were interrupted on purpose to receive this change of design. Re-check the repo state and keep what you've built
that still fits. Then carry on with the full task (`tasks/08_colonist_bridge.md`) plus the following.

The owner wants to play on colonist.io **on the same PC** that runs the AI, without the AI's browser taking their screen
or mouse. Copy the approach from the owner's other project, `C:\Users\nikhi\Downloads\GitHub\geoguessr-AI`. Read it for
reference, but don't modify it. The relevant parts: `scripts/wsl_setup.sh`, `scripts/wsl_screen.sh`,
`src/geoguessr_ai/desktop.py` (setup checks, `wsl --install -d Ubuntu`, the per-screen ports) and the README's "Where it plays".

## Where an AI plays (chosen per AI in the control panel)
1. **Hidden screen (WSL)**, the default once set up. Inside WSL's Ubuntu: Xvfb virtual screen → openbox → Chrome with a
   persistent profile per screen → x11vnc (localhost only) → websockify/noVNC. Screen N (1–3) is on display `:9N`
   and viewed at `http://localhost:608N/vnc.html?autoconnect=1&resize=scale`.
   Playwright inside WSL drives that Chrome (or Chrome launched by Playwright on that display), and the bridge process in WSL
   reports back to the Windows control panel over localhost HTTP/WebSocket. Or run the bridge on Windows and connect over
   CDP to the WSL Chrome on a localhost-only port, whichever is simpler and more robust. Document the choice.
2. **Own browser window** (Windows, headed Playwright), which needs nothing extra.

## Control panel additions
- A **setup** card that detects: WSL present? Ubuntu present? Ubuntu set up for the bridge (a `--check` like geoguessr's)?
  It offers one-click actions that open a visible terminal for `wsl --install -d Ubuntu` and for
  `wsl -d Ubuntu -e bash scripts/wsl_setup.sh`, because they need the owner's password. Never store or type the password.
- `scripts/wsl_setup.sh` (idempotent): xvfb, x11-utils, openbox, x11vnc, novnc, websockify, fonts, python3-venv, Google
  Chrome, and a venv at `~/catan-bridge-venv` with this repo installed (CPU torch only) plus playwright. Pin versions in a
  `scripts/wsl-constraints.txt` that matches the Windows venv. Models are read from the Windows checkout via `/mnt/c/...`,
  not copied.
- `scripts/wsl_screen.sh`: starts/stops screen N, cleans up leftovers from a crashed run, and everything listens on 127.0.0.1
  only.
- For each AI: **"Bot's screen"** embeds or opens the noVNC view, so the owner can watch, join the room by hand, or complete a
  login/challenge themselves on that screen. The same no-bypass rules apply.
- Up to 3 hidden screens at once (several AIs in one room, or separate rooms).

## Ownership and tests
You may also create `scripts/wsl_setup.sh`, `scripts/wsl_screen.sh` and `scripts/wsl-constraints.txt`. Unit-test the
command building, port mapping and setup-detection logic with WSL calls mocked. If WSL/Ubuntu is available in your
sandbox, try it for real and report the results. If not, say exactly what's unverified. Update `docs/colonist_bridge.md`
with a "Where it plays" section.
