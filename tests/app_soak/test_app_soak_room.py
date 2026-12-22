import asyncio
from unittest.mock import AsyncMock

from fastapi import WebSocket, WebSocketDisconnect
import pytest

from catan.server.room import Config, Room


@pytest.mark.parametrize("drop", ["before_send", "during_send", "queued_move"])
def test_disconnect_does_not_interrupt_room(drop: str) -> None:
    async def exercise() -> None:
        room = Room(Config(seats=["human", "human"], seed=12), "00000001", 42)
        gone, live = AsyncMock(spec=WebSocket), AsyncMock(spec=WebSocket)
        room.clients = {gone: 0, live: 1}
        gone.send_json.side_effect = WebSocketDisconnect(1006)
        if drop == "during_send":
            await room.publish(None)
            assert gone not in room.clients
            live.send_json.assert_awaited_once_with(room.message(1))
            assert room.wake.is_set()
        else:
            # A receive loop can exit after broadcast scheduling or before
            # a queued command acquires the room lock.
            room.clients.pop(gone)
            if drop == "before_send":
                await room.send(gone)
            else:
                await room.command(gone, {"delay_ms": 0}, None)
                assert room.config.delay_ms == 1100
            gone.send_json.assert_not_awaited()

    asyncio.run(exercise())
