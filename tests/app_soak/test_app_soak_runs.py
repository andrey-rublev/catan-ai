import asyncio
import os
from pathlib import Path

import pytest

from catan.server.soak import play, run


def test_app_soak_deterministic(tmp_path: Path) -> None:
    async def exercise() -> None:
        for seed in (43000, 43003, 43015):
            stats = await play(seed, tmp_path)
            assert stats["duplicate"] == stats["win"] == 1
            if seed % 2:
                assert stats["late"]

    asyncio.run(exercise())


@pytest.mark.skipif(not os.getenv("APP_SOAK_LONG"), reason="opt-in 200 games")
def test_app_soak_long() -> None:
    asyncio.run(run(200, 43000))
