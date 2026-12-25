"""Compare complete room moves against the frozen direct bot, including trade prompts."""
import asyncio
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

from catan.bots import HeuristicBot
from catan.engine import actions as A
from catan.rl.portable import PORTABLE, SOURCE, export
from catan.rl.trading import TradeBot, room_moves
from catan.server import coach, policies
from catan.server.room import Config, Room


@pytest.mark.skipif(not SOURCE.is_file(), reason="Install the released trader checkpoint")
@pytest.mark.parametrize("trades", [True, False])
def test_trader_room_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trades: bool) -> None:
    pytest.importorskip("torch")
    from catan.rl.model import load_model

    export(SOURCE, tmp_path / PORTABLE)
    model = load_model(SOURCE)
    assert model.trade_search == "selective"
    weights, values = model.networks()
    direct = TradeBot(weights, model.search, trade_search="selective", values=values)
    counts = Counter()
    samples = defaultdict(list)

    async def play() -> None:
        for i in range(8):
            # Same board, entropy and moves. Only one backend is available in
            # the portable room. Both use the normal automatic room selection.
            seats = ["heuristic"] * 4
            seats[i % 4] = "neural"
            config = Config(seats=seats, seed=1729 + i, player_trades=trades)
            torch_room = Room(config, "TEST0001", 42 + i)
            with monkeypatch.context() as patch:
                patch.setattr(policies, "CHECKPOINTS", tmp_path)
                portable_room = Room(config, "TEST0002", 42 + i)
            rooms = {"torch": torch_room, "portable": portable_room}
            for backend, room in rooms.items():
                policy = room.policies[i % 4]
                assert policy.backend == backend and policy.search
                assert policy.bot.model.trade_search == "selective"
            game = torch_room.game
            rival = HeuristicBot()
            while not game.is_over:
                moves = room_moves(game)
                if game.current_player != i % 4 or len(moves) == 1:
                    # Willing partners exercise the multi-accepter choice.
                    action = A.ACCEPT if A.ACCEPT in moves else rival.act(game, moves)
                    for room in rooms.values():
                        room.advance(action)
                    continue
                action = direct.act(game, moves)
                counts["choices"] += 1
                kind = A.decode(action).kind.name
                counts[kind] += 1
                is_trade = max(moves) >= A.OFFER
                if A.CANCEL in moves:
                    counts["multiple"] += len(game.state.accepted) > 1
                if A.OFFER <= action < A.DECLINE:
                    assert game.state.turn > 12
                    counts["retry"] += bool(game.state.offers)
                    ordinary = [m for m in moves if m < A.ACTION_SPACE_SIZE]
                    counts["prebuild"] += direct.planner.act(game, ordinary) != A.END_TURN
                if action >= A.OFFER and counts[kind] == 1:
                    view = game.state.public_view(game.current_player)
                    advice = coach.suggest(view, moves, coach.advisor(4, True))
                    assert advice["source"] == "Hard + search"
                    assert advice["candidates"][0]["id"] == action
                for backend, room in rooms.items():
                    start = perf_counter()
                    await room.bot_move()
                    ms = (perf_counter() - start) * 1000
                    samples[backend].append(ms)
                    if is_trade:
                        samples[backend + "_trade"].append(ms)
                    assert room.history[-1] == action
                    assert room.policies[i % 4].backend == backend
            if counts["choices"] >= 300 and (not trades or all(counts[k] for k in required)):
                break

    required = ("ACCEPT", "DECLINE", "CONFIRM", "CANCEL", "multiple", "retry", "prebuild")
    asyncio.run(play())
    print(dict(counts))
    for key, values in samples.items():
        print(key, len(values), "p50/p95/max ms", np.percentile(values, [50, 95, 100]).round(2))
    assert counts["choices"] >= 300
    if trades:
        assert all(counts[k] for k in required)
    else:
        assert not counts["OFFER"] and not counts["ACCEPT"]
