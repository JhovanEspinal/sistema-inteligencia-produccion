import asyncio

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from app import worker as worker_module
from app.worker import Worker


class FlakyQueue:
    def __init__(self) -> None:
        self.calls = 0

    async def next_item(self, timeout_s: int):
        self.calls += 1
        if self.calls == 1:
            raise RedisConnectionError("Redis caído")
        raise asyncio.CancelledError


async def test_a_redis_outage_does_not_kill_the_worker(monkeypatch):
    monkeypatch.setattr(worker_module, "REDIS_RETRY_DELAY_S", 0)
    queue = FlakyQueue()
    with pytest.raises(asyncio.CancelledError):
        await Worker(queue, graph=None, concurrency=1).consume()
    assert queue.calls == 2
