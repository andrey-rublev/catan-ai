"""Taking back a move: only what showed the player nothing new, only alone against bots."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from random import Random
from typing import Any

from fastapi import WebSocket
import pytest

from catan.engine import ActionType, Phase, decode
from catan.server.room import Config, REVERSIBLE, Room

HIDDEN = {"ROLL", "BUY_DEV", "MOVE_ROBBER", "PLAY_MONOPOLY", "OFFER", "CONFIRM", "ACCEPT", "DECLINE", "CANCEL",
          "END_TURN"}


class Client(WebSocket):
    def __init__(self) -> None:
        self.frame: dict[str, Any] = {}

    async def send_json(self, data: Any, mode: str = "text") -> None:
        self.frame = data


def make(seats: tuple[str, ...] = ("human", "random", "random", "random"), seed: int = 7, **more: Any) -> Room:
    return Room(Config(seats=list(seats), seed=seed, delay_ms=0, **more), "7A000000", seed)


def facts(room: Room) -> dict:
    """Everything a taken-back move must restore, hidden cards and coming dice included."""
    state = {k: v for k, v in vars(room.game.state).items() if k not in ("rng", "board")}
    return json.loads(json.dumps(dict(state=state, rng=room.game.state.rng.getstate(), log=room.log,
                                      moves=room.history, roll=room.roll, events=room.events), default=str))


def test_every_kind_is_decided() -> None:
    assert {k.name for k in REVERSIBLE} | HIDDEN == {k.name for k in ActionType}


@pytest.mark.parametrize("seed", range(6))
def test_whole_games(seed: int) -> None:
    room, rng, seen = make(seed=seed), Random(seed), set()
    rev = 0
    while not room.game.is_over and len(room.history) < 1500:
        seat = room.game.current_player
        if seat:
            room.advance(room.policies[seat].choose(room.game))
            assert not room.earlier
        else:
            moves = room.game.legal_actions()
            build = [m for m in moves if decode(m).kind in REVERSIBLE]
            move = rng.choice(build if build and rng.random() < .7 else moves)
            before, kind = facts(room), decode(move).kind
            room.advance(move)
            still = not room.game.is_over and room.game.current_player == 0
            assert bool(room.earlier) == (kind in REVERSIBLE and still)
            if room.earlier:
                room.take_back()
                seen.add(kind.name)
                assert facts(room) == before and room.rev == rev + 2 and room.message(0)["took_back"]
                rev = room.rev
                room.advance(move)
                assert not room.message(0)["took_back"]
        assert room.rev > rev
        rev = room.rev
    assert {"BUILD_SETTLEMENT", "BUILD_ROAD", "TRADE"} <= seen


def test_back_to_the_roll_and_no_further() -> None:
    room = make()
    rng = Random(1)
    # Play on until two moves in a row can be taken back.
    while len(room.earlier) < 2:
        seat = room.game.current_player
        moves = room.game.legal_actions()
        build = [m for m in moves if decode(m).kind in REVERSIBLE]
        room.advance(rng.choice(build or moves) if seat == 0 else room.policies[seat].choose(room.game))
        assert not room.game.is_over
    while room.earlier:
        room.take_back()
    with pytest.raises(ValueError):
        room.take_back()


@pytest.mark.parametrize("seats, remote", [(("human", "human", "random"), []), (("human", "human", "random"), [1])])
def test_not_with_other_people(seats: tuple[str, ...], remote: list[int]) -> None:
    room = make(seats, remote=remote)
    room.advance(room.game.legal_actions()[0])
    assert room.game.state.phase == Phase.SETUP_ROAD
    assert not room.message(0)["can_take_back"]
    with pytest.raises(ValueError):
        room.take_back()


def test_command_and_reload(tmp_path: Path) -> None:
    async def run() -> None:
        room, client = make(), Client()
        room.clients[client] = 0
        moves = room.game.legal_actions()
        await room.command(client, dict(action=moves[0], rev=0), tmp_path)
        assert client.frame["can_take_back"] and client.frame["rev"] == 1
        for bad in (dict(take_back=True), dict(take_back=True, rev=0), dict(take_back=1, rev=1)):
            with pytest.raises(ValueError):
                await room.command(client, bad, tmp_path)

        # A restart keeps the choice, because the moves are played again.
        again = Room.load(tmp_path / "7A000000.json")
        assert again.message(0)["can_take_back"]

        await room.command(client, dict(take_back=True, rev=1), tmp_path)
        assert client.frame["rev"] == 2 and not client.frame["can_take_back"] and not client.frame["log"]
        with pytest.raises(ValueError):
            await room.command(client, dict(action=moves[1], rev=0), tmp_path)
        await room.command(client, dict(action=moves[1], rev=2), tmp_path)
        loaded = Room.load(tmp_path / "7A000000.json")
        assert loaded.history == [moves[1]] and loaded.rev == room.rev == 3
    asyncio.run(run())


def test_saves_from_before(tmp_path: Path) -> None:
    room = make()
    room.save(tmp_path)
    path = tmp_path / "7A000000.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["undone"]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert Room.load(path).rev == 0
