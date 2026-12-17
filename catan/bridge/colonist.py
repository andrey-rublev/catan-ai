"""Colonist base tables. Public protocol reference 2026-08-23 (see docs for provenance).
This is the only module that knows the site, selectors, client calls or wire fields.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from random import Random
from typing import Any
from urllib.parse import urlsplit

from catan.engine import Board, Phase, PublicView, State, decode, longest_road_length

DEV = (11, 14, 15, 13, 12)
SITE = "https://colonist.io/"
ENDPOINT = "socket.svr.colonist.io"


def room_code(value: str) -> str:
    match = re.fullmatch(r"(?:https://colonist\.io/#|#)?([A-Za-z0-9]{4,16})", value.strip())
    if not match or match[1].lower() in {
        "ranked", "play", "casual", "matchmaking", "lobby", "spectate", "rooms", "bots", "login",
    }:
        raise ValueError("Use a private colonist.io/#CODE invitation or its code.")
    return match[1]


def room_url(code: str) -> str:
    return SITE + "#" + room_code(code)


def _point(item: dict, kind: str) -> tuple[int, int]:
    x, y = 2 * item["x"] + item["y"], 3 * item["y"]
    if kind == "tile":
        return x, y
    z = item["z"]
    if kind == "corner":
        return x, y + (-2, 2)[z]
    # Twice the midpoint, so diagonal edges also have integer coordinates.
    return 2 * x + (-1, -2, -1)[z], 2 * y + (-3, 0, 3)[z]


@dataclass(frozen=True)
class Layout:
    board: Board
    tiles: tuple[int, ...]
    corners: tuple[int, ...]
    edges: tuple[int, ...]

    @classmethod
    def read(cls, m: dict) -> Layout:
        midpoints = tuple(tuple(map(sum, zip(Board.vertex_xy[a], Board.vertex_xy[b])))
                          for a, b in Board.edge_vertices)

        def ids(field: str, kind: str, points: tuple) -> tuple[int, ...]:
            items = m[field]
            lookup = {_point(v, kind): int(i) for i, v in items.items()}
            if len(items) != len(points) or len(lookup) != len(points):
                raise ValueError("Expected a base island")
            return tuple(lookup[p] for p in points)

        tiles = ids("tileHexStates", "tile", Board.tile_xy)
        vertices = ids("tileCornerStates", "corner", Board.vertex_xy)
        edges = ids("tileEdgeStates", "edge", midpoints)
        hexes = [m["tileHexStates"][str(i)] for i in tiles]
        resources = tuple(h["type"] - 1 for h in hexes)
        numbers = tuple(h.get("diceNumber", 0) for h in hexes)
        by_edge = {midpoints.index(_point(port, "edge")): (port["type"] - 2) % 6
                   for port in m["portEdgeStates"].values()}
        ports = tuple(by_edge[e] for e in Board.harbor_edges)
        standard = Board.generate(0, beginner=True)
        for actual, expected in ((resources, standard.resources), (numbers, standard.numbers),
                                 (ports, standard.harbors)):
            if sorted(actual) != sorted(expected):
                raise ValueError("Unsupported map distribution")
        harbors = [-1] * 54
        for edge, port in by_edge.items():
            u, v = Board.edge_vertices[edge]
            harbors[u] = harbors[v] = port
        rolls = tuple(tuple(i for i, n in enumerate(numbers) if n and n == d) for d in range(13))
        return cls(Board(resources, numbers, ports, tuple(harbors), rolls), tiles, vertices, edges)


def merge(target: dict, changes: dict) -> None:
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            merge(target[key], value)
        else:
            target[key] = value


def project(raw: dict, me: int) -> dict:
    """Discard chat, identities and unknown data. Only take lengths of covered hands."""
    out = {k: raw[k] for k in ("mapState", "currentState", "bankState", "diceState",
                               "mechanicRobberState") if k in raw}
    dev = raw.get("mechanicDevelopmentCardsState", {})
    if "cards" in dev.get("bankDevelopmentCards", {}):
        out["deck"] = len(dev["bankDevelopmentCards"]["cards"])
    for field, players, hand in (
        ("players", raw.get("playerStates", {}), "resourceCards"),
        ("dev", dev.get("players", {}), "developmentCards"),
    ):
        out[field] = {}
        for key, data in players.items():
            row = out[field][str(key)] = {}
            for name in ("cardDiscardLimit", "bankTradeRatiosState", "developmentCardsUsed"):
                if name in data:
                    row[name] = data[name]
            if "victoryPointsState" in data:
                scores = data["victoryPointsState"]
                row["awards"] = {k: scores[k] for k in ("2", "3") if k in scores}
            if "cards" in data.get(hand, {}):
                cards = data[hand]["cards"]
                row["count"] = len(cards)
                if str(key) == str(me):
                    row["cards"] = cards
    if "activeOffers" in raw.get("tradeState", {}):
        out["offers"] = {key: bool(offer and not offer.get("isBankTrade")
                                   and offer.get("creator") != me)
                         for key, offer in raw["tradeState"]["activeOffers"].items()}
    return out


def replay_frame(fields: dict, me: int, order: tuple[int, ...], full: bool) -> dict:
    """Keep a replayable wire envelope, replacing covered arrays with card backs."""
    game = {key: value for key, value in fields.items() if key.endswith("State")}
    development: dict = {"players": {}}
    game["mechanicDevelopmentCardsState"] = development
    if "deck" in fields:
        development["bankDevelopmentCards"] = {"cards": [10] * fields["deck"]}
    game["playerStates"] = {}
    for rows, dest, hand, back in (
        (fields["players"], game["playerStates"], "resourceCards", 0),
        (fields["dev"], development["players"], "developmentCards", 10),
    ):
        for key, row in rows.items():
            clean = {k: v for k, v in row.items() if k not in ("cards", "count", "awards")}
            if "awards" in row:
                clean["victoryPointsState"] = row["awards"]
            if "count" in row:
                clean[hand] = {"cards": row.get("cards", [back] * row["count"])}
            dest[key] = clean
    payload = dict(gameState=game, playerColor=me, playOrder=order) if full else dict(diff=game)
    return {"data": {"type": 4 if full else 91, "payload": payload}}


class ColonistState:
    def __init__(self, log: Path | None = None):
        self.log = log
        self.state: dict = {}
        self.order: tuple[int, ...] = ()
        self.me = -1
        self.layout: Layout | None = None
        self.snapshots = 0
        self.bought = [0] * 5
        self.played = False
        self.problem = ""

    def receive(self, frame: bytes | str) -> None:
        import msgpack
        try:
            message = (msgpack.unpackb(frame, strict_map_key=False) if isinstance(frame, bytes)
                       else json.loads(frame))
        except (ValueError, TypeError):
            return
        data = message.get("data") if isinstance(message, dict) else None
        if not isinstance(data, dict) or not isinstance(data.get("payload"), dict):
            return
        payload, kind = data["payload"], data.get("type")
        try:
            if kind == 4 and "gameState" in payload:
                self.me = payload["playerColor"]
                self.order = tuple(payload["playOrder"])
                if self.me not in self.order or not 2 <= len(set(self.order)) == len(self.order) <= 4:
                    raise ValueError("Unsupported seats")
                update = project(payload["gameState"], self.me)
                self.layout = Layout.read(update["mapState"])
                self.snapshots += 1
                self.problem = ""
                full = True
            elif kind == 91 and "diff" in payload and self.state and not self.problem:
                update = project(payload["diff"], self.me)
                full = False
            else:
                return
            if self.log:
                with self.log.open("a", encoding="utf8") as f:
                    print(json.dumps(replay_frame(update, self.me, self.order, full)), file=f)
            self.apply(update, full)
        except (KeyError, TypeError, ValueError, AttributeError, IndexError):
            self.problem = "Unsupported game frame. Check the base map, seat and client version."

    def apply(self, update: dict, full: bool) -> None:
        old_turn = self.state.get("currentState", {}).get("completedTurns")
        dev = self.state.get("dev", {}).get(str(self.me), {})
        old_cards = dev.get("cards", [])
        used = len(dev.get("developmentCardsUsed", []))
        if full:
            self.state = update
        else:
            merge(self.state, update)
        new = self.state["dev"][str(self.me)]
        current = self.state["currentState"]
        if current["completedTurns"] != old_turn:
            self.bought = [0] * 5
            self.played = False
        elif current["currentTurnPlayerColor"] == self.me:
            for i, code in enumerate(DEV):
                self.bought[i] += max(0, new["cards"].count(code) - old_cards.count(code))
            self.played |= len(new.get("developmentCardsUsed", [])) > used

    @property
    def action(self) -> int:
        return self.state["currentState"]["actionState"]

    def view(self) -> PublicView:
        layout, data = self.layout, self.state
        if self.problem or not layout:
            raise ValueError("No valid snapshot")
        n, p = len(self.order), self.order.index(self.me)
        keys = list(map(str, self.order))
        s = State(layout.board, n, Random(0), 500)
        current, m, dice = data["currentState"], data["mapState"], data["diceState"]
        s.turn_player = s.current_player = self.order.index(current["currentTurnPlayerColor"])
        s.robber = layout.tiles.index(data["mechanicRobberState"]["locationTileIndex"])
        s.bank = [data["bankState"]["resourceCards"][str(i)] for i in range(1, 6)]
        for i, corner in enumerate(layout.corners):
            row = m["tileCornerStates"][str(corner)]
            if row.get("owner") is not None:
                s.owners[i] = self.order.index(row["owner"])
                s.buildings[i] = row["buildingType"]
        for i, edge in enumerate(layout.edges):
            owner = m["tileEdgeStates"][str(edge)].get("owner")
            if owner is not None:
                s.roads[i] = self.order.index(owner)
        players = [data["players"][k] for k in keys]
        dev = [data["dev"][k] for k in keys]
        counts = tuple(row["count"] for row in players)
        s.resources[p] = [players[p]["cards"].count(i) for i in range(1, 6)]
        s.dev_cards[p] = [dev[p]["cards"].count(code) for code in DEV]
        if (sum(s.resources[p]) != counts[p] or sum(s.dev_cards[p]) != dev[p]["count"]
                or sum(s.bank) + sum(counts) != 95
                or any(not 0 <= b <= 19 - a for b, a in zip(s.bank, s.resources[p]))):
            raise ValueError("Card counts have not settled")
        s.dev_played = self.played
        s.bought_this_turn = self.bought.copy()
        for i, row in enumerate(players):
            s.knights[i] = dev[i].get("developmentCardsUsed", []).count(11)
            s.road_lengths[i] = longest_road_length(s, i)
            if row.get("awards", {}).get("2"):
                s.longest_road = i
            if row.get("awards", {}).get("3"):
                s.largest_army = i
            s.trade_rates[i] = [row["bankTradeRatiosState"][str(k)] for k in range(1, 6)]
        s.dice_roll = dice["dice1"] + dice["dice2"] if dice["diceThrown"] else 0
        s.setup_index = min(2 * n, sum(owner >= 0 for owner in s.roads))
        s.turn = 0 if self.action in (1, 3) else max(1, current["completedTurns"] - 2 * n + 1)
        s.phase = {0: Phase.MAIN if s.dice_roll else Phase.PRE_ROLL,
                   1: Phase.SETUP_SETTLEMENT, 3: Phase.SETUP_ROAD, 5: Phase.FREE_ROAD,
                   24: Phase.ROBBER, 25: Phase.ROBBER, 28: Phase.DISCARD,
                   30: Phase.FREE_ROAD, 31: Phase.FREE_ROAD}[self.action]
        if s.phase == Phase.SETUP_ROAD:
            anchors = [v for v, owner in enumerate(s.owners) if owner == s.turn_player and
                       all(s.roads[e] != owner for e in s.board.vertex_edges[v])]
            s.setup_vertex, = anchors
        elif s.phase == Phase.DISCARD:
            s.pending_discards = [c // 2 if c > row["cardDiscardLimit"] else 0
                                  for row, c in zip(players, counts)]
            s.current_player = p if s.pending_discards[p] else next(
                (i for i, due in enumerate(s.pending_discards) if due), -1)
        elif s.phase == Phase.FREE_ROAD:
            s.free_roads = 2 if self.action == 30 else 1
        return replace(s.public_view(p), resource_counts=counts, deck_size=data["deck"],
                       dev_counts=tuple(row["count"] for row in dev))


@dataclass(frozen=True)
class Call:
    method: str
    args: tuple = ()
    gate: int | None = None


def translate(ids: list[int], view: PublicView, layout: Layout, order: tuple[int, ...]) -> list[Call]:
    kind, a, b = decode(ids[0])
    name = kind.name
    if name.startswith("BUILD_"):
        index = (layout.edges if name == "BUILD_ROAD" else layout.corners)[a]
        method = "confirmBuild" + name[6:].title()
        if view.phase == Phase.MAIN:
            method += "SkippingSelection"
        return [Call(method, (index,))]
    if name == "MOVE_ROBBER":
        calls = [Call("selectedTile", (layout.tiles[a],))]
        if b >= 0:
            calls.append(Call("selectPlayer", (order[b],), 27))
        return calls
    if name == "TRADE":
        return [Call("createTrade", (dict(creator=order[view.player], isBankTrade=True,
                                          offeredResources=[a + 1] * view.trade_rates[view.player][a],
                                          wantedResources=[b + 1]),))]
    if name == "DISCARD":
        return [Call("selectCards", ([decode(i).a + 1 for i in ids],))]
    if name.startswith("PLAY_"):
        card = {"PLAY_KNIGHT": 11, "PLAY_ROAD_BUILDING": 14, "PLAY_MONOPOLY": 13,
                "PLAY_YEAR_OF_PLENTY": 15}[name]
        calls = [Call("clickedDevelopmentCard", (card,))]
        if a >= 0:
            cards = [a + 1] + ([b + 1] if b >= 0 else [])
            calls.append(Call("selectCards", (cards,), 33 if card == 13 else 32))
        return calls
    return [Call({"BUY_DEV": "buyDevCard", "ROLL": "clickedDice", "END_TURN": "clickedPassTurn"}[name])]


def confirmed(before: PublicView, after: PublicView, ids: list[int]) -> bool:
    kind, a, b = decode(ids[0])
    p = before.player
    match kind.name:
        case "BUILD_ROAD":
            return after.roads[a] == p
        case "BUILD_SETTLEMENT" | "BUILD_CITY":
            return after.owners[a] == p and after.buildings[a] > before.buildings[a]
        case "ROLL":
            return bool(after.dice_roll)
        case "END_TURN":
            return after.turn > before.turn or after.turn_player != p
        case "BUY_DEV":
            return after.dev_counts[p] > before.dev_counts[p]
        case "DISCARD":
            return after.resource_counts[p] == before.resource_counts[p] - len(ids)
        case "MOVE_ROBBER":
            return after.robber == a and after.phase != Phase.ROBBER
        case "TRADE":
            return after.resources[b] > before.resources[b] and after.resources[a] < before.resources[a]
        case _:
            return after.dev_counts[p] < before.dev_counts[p]


# Use the client sender for sequencing. Never construct authentication or handshake frames.
_SEND = """([method, args]) => {
  let sender = window.socketGameSend;
  if (!sender && Array.isArray(window.webpackChunkkatan)) {
    window.webpackChunkkatan.push([[crypto.randomUUID()], {}, load => {
      const ids = Object.keys(load.m).filter(id => String(load.m[id]).includes('socketGameSend'));
      for (const id of ids) {
        const exports = load(id);
        for (const item of Object.values(exports ?? {})) {
          const candidate = item?.socketGameSend;
          if (typeof candidate?.confirmBuildSettlement === 'function') {
            sender = candidate;
            return;
          }
        }
      }
    }]);
  }
  if (typeof sender?.[method] !== 'function') return false;
  if (method === 'selectCards') sender.selectCardsState(...args);
  sender[method](...args);
  return true;
}"""


class Client:
    def __init__(self, page: Any, code: str, log: Path):
        self.page = page
        self.code = code
        self.feed = ColonistState(log)
        self.private = False
        self.challenge = False
        self.disconnected = False
        self.declined: set[str] = set()
        self.socket = None
        page.on("websocket", self.connect)
        page.on("framenavigated", self.navigation)
        page.on("popup", self.popup)

    def popup(self, _: Any) -> None:
        self.challenge = True

    def navigation(self, frame: Any) -> None:
        if frame == self.page.main_frame:
            self.private = False
            self.feed = ColonistState(self.feed.log)
        elif urlsplit(frame.url).hostname == "challenges.cloudflare.com":
            self.challenge = True

    def connect(self, socket: Any) -> None:
        if urlsplit(socket.url).hostname != ENDPOINT:
            return
        if self.socket is not None:
            self.feed = ColonistState(self.feed.log)
        self.socket = socket
        self.disconnected = False

        def receive(raw: bytes | str) -> None:
            if (self.socket is socket and self.private and not self.challenge
                    and self.page.url == room_url(self.code)):
                self.feed.receive(raw)

        socket.on("framereceived", receive)
        socket.on("close", lambda _: self.closed(socket))

    def closed(self, socket: Any) -> None:
        if socket is self.socket:
            self.disconnected = True

    def inspect(self) -> str:
        """Fail closed if redirected or if we have not witnessed a private lobby."""
        page = self.page
        if self.challenge or re.search(r"/(login|auth|challenge)(?:/|$|\?)", page.url) or page.locator(
            'input[type=password]:visible, iframe[title*="challenge" i]:visible, '
            'iframe[src*="captcha" i]:visible, #challenge-running:visible, '
            '[role=dialog]:visible:has-text("Log in"), [role=dialog]:visible:has-text("Sign in"), '
            '[role=dialog]:visible:has-text("Login"), input[autocomplete="one-time-code"]:visible'
        ).count() or re.search(r"just a moment|security verification|sign in|log in", page.title(), re.I):
            return "manual"
        if page.url != room_url(self.code):
            self.private = False
            return "redirect"
        if self.private and page.locator("button[class*='continueButton']:visible").count():
            return "finished"
        if page.locator("#scene_room_container").is_visible():
            rule = page.locator('#room_center_rules_settings .item-scroll-cell.selected:has-text("Private Game")')
            link = page.locator("#room_center_link")
            if not rule.count() or not link.count():
                self.private = False
                return "unverified"
            try:
                self.private = room_code(link.inner_text().strip().removeprefix("https://")
                                         .removeprefix("colonist.io/")) == self.code
            except ValueError:
                self.private = False
            return "lobby" if self.private else "unverified"
        if self.feed.problem:
            raise RuntimeError(self.feed.problem)
        if self.feed.state and not self.private:
            return "unverified"
        if self.disconnected:
            return "disconnected"
        return "table" if self.private and self.feed.state else "connecting"

    def ready(self, name: str) -> None:
        field = self.page.locator('#scene_room_container input[placeholder="Guest name"]:visible')
        if field.count() == 1 and field.is_editable() and field.input_value() != name:
            field.fill(name)
            field.press("Enter")
            return
        ready = self.page.locator("#room_center_checkbox_ready")
        if ready.is_visible() and ready.is_enabled() and not ready.is_checked():
            ready.check(timeout=1500)

    def decline(self) -> bool:
        outstanding = {key for key, active in self.feed.state.get("offers", {}).items() if active}
        if not outstanding - self.declined:
            return False
        button = self.page.locator(
            'button[aria-label="Decline trade"]:visible, button[title="Reject trade"]:visible, '
            '[class*="trade" i] button:visible:text-is("Decline")')
        if button.count() != 1:
            return False
        button.click(timeout=1200)
        self.declined.add(next(iter(outstanding - self.declined)))
        return True

    def send(self, call: Call, expected: PublicView | None = None) -> None:
        if self.inspect() != "table" or self.feed.problem:
            raise RuntimeError("Table changed. Check the bot’s screen before resuming.")
        if expected is not None and self.feed.view() != expected:
            raise RuntimeError("The position changed during approval. Resume to get a new suggestion.")
        if call.gate is not None and self.feed.action != call.gate:
            raise RuntimeError("The selection changed. Check the table before resuming.")
        if not self.page.evaluate(_SEND, [call.method, call.args]):
            raise RuntimeError("Client controls changed. Check the browser and update the adapter.")
