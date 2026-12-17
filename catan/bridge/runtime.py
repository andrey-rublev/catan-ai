"""One synchronous Playwright worker per profile, isolated from FastAPI's event loop."""
from __future__ import annotations

import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from random import Random
from threading import Event, Lock, Thread
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from catan.engine import Phase, PublicView
from catan.rl.search import determinize

from . import colonist as site
from .screens import ROOT, desktop, viewer

DATA = ROOT / "runs" / "bridge"
MESSAGES = {
    "manual": "Complete the login or challenge yourself on Bot’s screen, then resume.",
    "redirect": "Outside the supplied room. Open the exact private invite on Bot’s screen, then resume.",
    "unverified": "Cannot confirm this private lobby. Check Private Game and the invitation.",
    "disconnected": "Socket disconnected. Reconnect in the browser before resuming.",
}


class Options(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,19}$")
    room: str
    screen: int = Field(default=0, strict=True, ge=0, le=3)
    model: str = "latest"
    delay: float = Field(default=2, ge=0, le=60, allow_inf_nan=False)
    auto: bool = True
    private: Literal[True]

    @field_validator("name")
    @classmethod
    def safe_name(cls, name: str) -> str:
        if name.upper() in {"CON", "AUX", "PRN", "NUL", *(f"{s}{n}" for s in ("COM", "LPT")
                                                          for n in range(1, 10))}:
            raise ValueError("Reserved profile name")
        return name

    @field_validator("room")
    @classmethod
    def invite(cls, room: str) -> str:
        return site.room_code(room)


@dataclass
class Proposal:
    before: PublicView
    ids: list[int]
    calls: list[site.Call]
    label: str
    due: float
    sent: float = 0
    reread: int | None = None


class Player:
    def __init__(self, options: Options):
        self.options = options
        self.key = uuid4().hex
        self.stop = Event()
        self.focus = Event()
        self.lock = Lock()
        self.thread = Thread(target=self.run, daemon=True, name=f"bridge-{options.name}")
        self.status: dict[str, Any] = dict(
            id=self.key, name=options.name, screen=options.screen,
            viewer=viewer(options.screen) if options.screen else None,
            phase="Connecting", auto=options.auto, paused=False, closed=False,
            model="Medium" if options.model == "medium" else "Trained AI",
            events=[], suggestion=None, stats=None, warning="", error="", delay=options.delay,
        )
        self.approved = ""
        self.proposal: Proposal | None = None
        self.policy: Policy | None = None
        self.last_pause = 0

    def update(self, **changes: Any) -> None:
        with self.lock:
            self.status.update(changes)

    def log(self, message: str) -> None:
        with self.lock:
            entry = dict(time=time.strftime("%H:%M:%S"), text=message)
            self.status["events"] = [entry, *self.status["events"][:39]]

    def snapshot(self) -> dict:
        with self.lock:
            return self.status.copy()

    def control(self, command: str, token: str = "") -> None:
        with self.lock:
            if command == "stop":
                self.stop.set()
                self.status["phase"] = "Stopping"
            elif command == "focus":
                self.focus.set()
            elif command == "approve":
                if (self.status["paused"] or self.status["auto"] or not token or
                        token != (self.status["suggestion"] or {}).get("token")):
                    raise ValueError("This suggestion has expired")
                self.approved = token
            elif command in ("pause", "resume"):
                self.status.update(paused=command == "pause", error="")
                self.approved = ""
                self.last_pause += 1
            elif command in ("auto", "review"):
                self.status["auto"] = command == "auto"
                self.approved = ""
            else:
                raise ValueError("Unknown command")

    def pause(self, reason: str) -> None:
        self.control("pause")
        self.update(error=reason, suggestion=None)
        self.log(reason)
        if self.proposal and not self.proposal.sent:
            self.proposal = None

    def choose(self, client: site.Client, view: PublicView) -> Proposal:
        from catan.server.policies import Policy, checkpoint
        from catan.server.views import action_data

        if self.policy is None:
            model = self.options.model
            neural = model != "medium" and view.num_players == 4
            path = None
            if neural:
                try:
                    path = str(checkpoint(None if model == "latest" else model))
                except ValueError:
                    neural = False
            self.policy = Policy("neural" if neural else "heuristic", path)
            if self.policy.kind == "neural" and path:
                self.update(model=Path(path).parent.name)
        game = determinize(view, Random())
        ids, labels = [], []
        while True:
            action = self.policy.choose(game)
            ids.append(action)
            labels.append(action_data(action, view)["label"])
            if view.phase != Phase.DISCARD or len(ids) == view.pending_discards[view.player]:
                break
            game.step(action)
        if self.policy.kind != "neural":
            self.update(model="Medium")
            if view.num_players == 4 and self.options.model != "medium":
                self.update(warning="Model unavailable. Playing with Medium.")
        feed = client.feed
        assert feed.layout
        return Proposal(view, ids, site.translate(ids, view, feed.layout, feed.order),
                        ", ".join(labels), time.monotonic() + self.options.delay)

    def tick(self, client: site.Client) -> None:
        feed, pending = client.feed, self.proposal
        now = time.monotonic()
        if feed.problem:
            raise RuntimeError(feed.problem)
        if pending and pending.sent:
            if pending.calls and feed.action == pending.calls[0].gate:
                client.send(pending.calls.pop(0))
                pending.sent = now
                return
            if feed.action not in (27, 32, 33) and site.confirmed(pending.before, feed.view(), pending.ids):
                self.log("Confirmed · " + pending.label)
                self.proposal = None
                return
            if now - pending.sent > 6:
                if pending.reread is None:
                    self.log("No confirmation. Requesting a fresh position.")
                    pending.reread = feed.snapshots
                    pending.sent = now
                    client.send(site.Call("requestGameState"))
                else:
                    self.proposal = None
                    self.control("review")
                    self.pause("Move unconfirmed. Inspect the table and resume in review mode.")
            return
        view = feed.view()
        if pending and view != pending.before:
            self.proposal = pending = None
            self.update(suggestion=None)
            self.log("Position changed. Previous suggestion cleared.")
        playing = view.current_player == view.player
        self.update(phase="Playing" if playing else "Waiting",
                    stats=dict(turn=view.turn, vp=view.my_vp, hand=view.resources,
                               dev=view.dev_cards, players=view.num_players))
        if view.num_players != 4:
            self.update(model="Medium", warning=f"{view.num_players} seats. Trained AI requires four. Using Medium.")
        if client.decline():
            self.log("Declined a player trade.")
            return
        if not playing:
            return
        if not pending:
            self.proposal = self.choose(client, view)
            self.update(suggestion=dict(token=uuid4().hex, label=self.proposal.label))
            return
        if now < pending.due:
            return
        with self.lock:
            suggestion = self.status["suggestion"]
            if self.stop.is_set() or self.status["paused"] or not suggestion:
                return
            if not self.status["auto"] and self.approved != suggestion["token"]:
                return
            self.approved = ""
            self.status["suggestion"] = None
        if feed.view() != pending.before:
            self.proposal = None
            return
        client.send(pending.calls.pop(0), expected=pending.before)
        pending.sent = now
        self.log("Sent · " + pending.label)

    def drive(self, page: Any) -> None:
        log = DATA / "logs" / f"{self.options.name}-{self.key}.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        client = site.Client(page, self.options.room, log)
        self.log("Opening the private invitation.")
        page.goto(site.room_url(self.options.room), wait_until="domcontentloaded", timeout=45000)
        since = time.monotonic()
        previous = ""
        pause_count = 0
        while not self.stop.is_set():
            page.wait_for_timeout(180)
            if self.focus.is_set():
                self.focus.clear()
                page.bring_to_front()
            if self.status["paused"]:
                continue
            if pause_count != self.last_pause:
                pause_count = self.last_pause
                client.challenge = False
                since = time.monotonic()
            try:
                state = client.inspect()
                if state != previous:
                    previous, since = state, time.monotonic()
                elapsed = time.monotonic() - since
                if state == "finished":
                    self.update(phase="Finished", suggestion=None)
                    self.log("Game finished.")
                    return
                if state in MESSAGES:
                    if state == "manual" or elapsed > 3:
                        self.pause(MESSAGES[state])
                elif state == "lobby":
                    if self.status["phase"] != "In lobby":
                        self.log("Private room verified. Waiting for the host.")
                        self.update(phase="In lobby")
                    client.ready(self.options.name)
                elif state == "table":
                    self.tick(client)
                elif elapsed > 35:
                    self.pause("No table yet. Check for a login or challenge on Bot’s screen.")
            except (ValueError, KeyError, TypeError, IndexError):
                self.pause("Cannot reconstruct the position. Check the game version and base rules.")
            except RuntimeError as e:
                self.pause(str(e))

    def run(self) -> None:
        try:
            from playwright.sync_api import sync_playwright
            with ExitStack() as stack:
                pw = stack.enter_context(sync_playwright())
                if self.options.screen:
                    address = stack.enter_context(desktop(self.options.screen, self.stop))
                    browser = pw.chromium.connect_over_cdp(address, timeout=10000)
                    context = browser.contexts[0]
                else:
                    profile = DATA / "profiles" / self.options.name
                    context = pw.chromium.launch_persistent_context(profile, headless=False, no_viewport=True)
                    stack.callback(context.close)
                self.drive(context.pages[0] if context.pages else context.new_page())
        except ImportError:
            self.update(phase="Error", error="Install the bridge extra and Playwright Chromium.")
        except Exception as exc:
            message = str(exc) if type(exc) is RuntimeError else (
                f"{type(exc).__name__} opening or driving the browser. Check Chromium, profile and network.")
            self.update(phase="Error", error=message)
            self.log(message)
        finally:
            if self.stop.is_set():
                self.update(phase="Stopped", error="")
            self.update(closed=True, paused=False, suggestion=None)
