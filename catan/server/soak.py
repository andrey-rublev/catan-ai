"""Deterministic room integration checks. Run with python -m catan.server.soak."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi import WebSocket, WebSocketDisconnect

from catan.engine import DevCard, decode
from catan.engine.state import DECK
from . import history, policies
from .room import Config, Room
from .views import PRIVATE, PUBLIC, action_data

LEVELS = ("random", "heuristic", "city", "road", "army", "port", "raider",
          "hotseat", "torch", "portable")
MODEL = policies.CHECKPOINTS / policies.HARD_ORDER[0]
PUBLIC_KEYS = set(PUBLIC) | set("""
player board phase actions offers_left offer accepted rev log roll trade_result events
colors paused delay_ms seats backends search requested can_take_back took_back forced
""".split())


class Client(WebSocket):
    """Keep the actual broadcast to drive the next decision."""
    dropped = False

    def __init__(self) -> None:
        self.frame: dict = {}

    async def send_json(self, data: dict) -> None:
        if self.dropped:
            raise WebSocketDisconnect(1006)
        self.frame = data


def configuration(seed: int) -> tuple[str, bool]:
    return LEVELS[seed // 2 % len(LEVELS)], bool(seed % 2)


def available(level: str) -> bool:
    if level == "torch":
        from importlib.util import find_spec
        return (MODEL / "best.pt").is_file() and find_spec("torch") is not None
    if level == "portable":
        return all((MODEL / name).is_file() for name in ("hard.npz", "hard.json"))
    return True


def make_room(seed: int, save: Path | None = None) -> Room:
    level, trades = configuration(seed)
    hard = level in ("torch", "portable")
    seats = ["human"] + ["neural" if hard else level] * 3
    if level == "hotseat":
        seats = ["human", "human", "heuristic", "random"]
    # Restrict discovery to the requested release, including on restart.
    model = MODEL / ("best.pt" if level == "torch" else "hard.npz")
    with patch.object(policies, "candidates", lambda path: iter([model])) if hard else nullcontext():
        room = Room.load(save) if save else Room(
            Config(seats=seats, seed=seed, player_trades=trades, delay_ms=0), "00000001", seed)
    for seat, policy in room.policies.items():
        stream = f"{seed}:{seat}:{len(room.history)}"
        policy.rng.seed(stream)
        if policy.kind == "random":
            policy.bot = policy.bot.for_game(Random(stream).getrandbits(64))
    return room


def choose(actions: list[dict], rng: Random) -> dict:
    # Make occasional offers, accept when possible, prefer scoring to passing.
    offers = [a for a in actions if a["kind"] == "OFFER"]
    if offers and rng.random() < .25:
        return rng.choice(offers)
    priority = {"CONFIRM": 6, "ACCEPT": 6, "BUILD_CITY": 5, "BUILD_SETTLEMENT": 4,
                "BUY_DEV": 3, "BUILD_ROAD": 2, "OFFER": -1, "END_TURN": 0}
    return max(actions, key=lambda a: priority.get(a["kind"], 1) + rng.random())


def check(room: Room, clients: dict[int, Client], rev: int, played: Counter) -> None:
    state = room.game.state
    public = room.message(None)
    assert public.keys() == PUBLIC_KEYS | ({"scores"} if room.game.is_over else set())
    assert public["rev"] == rev and not public["actions"]
    assert not public.keys() & set(PRIVATE)
    assert public["resource_counts"] == tuple(map(sum, state.resources))
    assert public["dev_counts"] == tuple(map(sum, state.dev_cards))
    if rev and decode(room.history[-1]).kind.name == "DISCARD":
        assert public["log"][-1][1] == "discarded a card"
    for event in public["events"]:
        if event["kind"] == "steal":
            assert event.keys() == {"kind", "source", "player", "count"}
    for p in range(state.num_players):
        frame = clients[p].frame if p in clients else room.message(p)
        own = state.public_view(p)
        assert frame["resources"] == tuple(state.resources[p])
        assert frame["dev_cards"] == tuple(state.dev_cards[p])
        expected = {k: getattr(own, k) for k in PRIVATE}
        actions = []
        if p == state.current_player and not room.game.is_over:
            actions = [action_data(i, own) for i in room.game.legal_actions()]
            assert actions and (p in room.policies or room.clients.get(clients[p]) == p)
        assert frame == dict(public, player=p, actions=actions, **expected)
    for r, pile in enumerate(zip(state.bank, *state.resources)):
        assert min(pile) >= 0 and sum(pile) == 19, (r, pile)
    for card, pile in enumerate(zip(*state.dev_cards)):
        assert min(pile) >= 0
        assert sum(pile) + state.dev_deck.count(card) + played[card] == DECK.count(card)
    level, _ = configuration(room.config.seed)
    for p, policy in room.policies.items():
        assert policy.kind == room.config.seats[p] and policy.bot is not None
        if policy.kind == "neural":
            assert policy.backend == level and policy.search


async def play(seed: int, directory: Path) -> Counter:
    rng = Random(seed)
    stats, played = Counter(), Counter()
    late = []
    rev, action = 0, "create"
    try:
        room = make_room(seed)
        clients = {p: Client() for p in room.tokens.values()}
        for p, client in clients.items():
            room.clients[client] = p
        await room.command(clients[0], {"delay_ms": 150}, None)
        assert clients[0].frame["delay_ms"] == 150
        check(room, clients, rev, played)
        while not room.game.is_over:
            assert rev < 20000, "no progress"
            p = room.game.current_player
            if rev == 24:
                clients[0].dropped = True
            if p in clients:
                client = clients[p]
                action = choose(client.frame["actions"], rng)
                msg = dict(action=action["id"], rev=rev)
                await room.command(client, msg, None)
            else:
                action = f"bot {p}"
                await room.bot_move()
                action = decode(room.history[-1])
                await room.publish(None)
            rev += 1
            kind = decode(room.history[-1]).kind.name
            if kind.startswith("PLAY_"):
                played[DevCard[kind[5:]]] += 1
            if rev == 25:
                assert clients[0] not in room.clients
                clients[0] = Client()
                room.clients[clients[0]] = 0
                await room.send(clients[0])
                assert clients[0].frame == room.message(0)
            if p in clients and (rev == 1 or kind in ("ACCEPT", "DECLINE")):
                late.append((p, msg))
            # Keep replies in flight until the offer has closed.
            while late and room.game.state.pending_offer is None:
                seat, stale = late.pop()
                action = f"stale {stale}"
                try:
                    await room.command(clients[seat], stale, None)
                except ValueError:
                    stats["duplicate" if rev == 1 else "late"] += 1
                else:
                    raise AssertionError("stale move accepted")
            check(room, clients, rev, played)
            if rev == 45:
                action = "reload"
                room.save(directory)
                restored = make_room(seed, directory / (room.code + ".json"))
                assert restored.tokens == room.tokens
                for token, seat in restored.tokens.items():
                    client = clients[seat] = Client()
                    restored.clients[client] = restored.tokens[token]
                    await restored.send(client)
                    assert client.frame == room.message(seat)
                room = restored
                check(room, clients, rev, played)
        action = "archive"
        final = room.message(None)
        assert final["winner"] is not None or final["turn"] == 500
        assert not late
        room.save(directory)
        restored = make_room(seed, directory / (room.code + ".json"))
        for p in range(room.game.state.num_players):
            assert restored.message(p) == room.message(p)
        replay, _ = history.capture(room)
        replay = history.Replay.model_validate_json(replay.model_dump_json())
        assert replay.scores == final["scores"] and replay.winner == final["winner"]
        assert len(replay.steps) == rev + 1
        final["fog"] = final["board"]["fog"]
        for key, value in replay.steps[-1].model_dump(exclude={"event", "chances", "coach"}).items():
            assert value == (list(final[key]) if isinstance(value, list) else final[key]), key
        stats["draw" if replay.winner is None else "win"] += 1
        return stats
    except Exception as exc:
        raise AssertionError(f"seed={seed} config={configuration(seed)} step={rev} action={action}") from exc


async def run(games: int, seed: int) -> None:
    totals, results = Counter(), Counter()
    with TemporaryDirectory() as directory:
        for current in range(seed, seed + games):
            level, trades = configuration(current)
            if not available(level):
                print(f"SKIP seed={current} missing {level} v6a-trader")
                continue
            stats = await play(current, Path(directory))
            results.update(stats)
            totals[level, trades] += 1
            print(current, level, trades, dict(stats), flush=True)
    print(dict(totals), dict(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    asyncio.run(run(args.games, args.seed))
