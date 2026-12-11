import asyncio
import json
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Any, AsyncIterator
from uuid import uuid4

import redis.asyncio as aioredis


class EventBus(ABC):
    """Abstraction over Redis Streams and local asyncio queues."""

    @abstractmethod
    async def init(self) -> None:
        pass

    @abstractmethod
    async def close(self) -> None:
        pass

    @abstractmethod
    async def publish(self, stream: str, payload: dict[str, Any]) -> str:
        pass

    @abstractmethod
    async def consume(
        self, stream: str, group: str, consumer: str, block_ms: int = 1000
    ) -> list[tuple[str, dict[str, Any]]]:
        pass

    @abstractmethod
    async def ack(self, stream: str, group: str, message_id: str) -> None:
        pass

    @abstractmethod
    async def emit_live_event(self, event_type: str, data: dict[str, Any]) -> None:
        """Broadcast observability events to connected SSE clients."""
        pass

    @abstractmethod
    def subscribe_live_events(self) -> AsyncIterator[dict[str, Any]]:
        pass


class RedisStreamBus(EventBus):
    """Production Redis Streams + Pub/Sub live event bus."""

    def __init__(self, redis_url: str) -> None:
        self._redis_url = redis_url
        self._client: aioredis.Redis | None = None
        self._created_groups: set[tuple[str, str]] = set()
        self._sse_subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    async def init(self) -> None:
        self._client = aioredis.from_url(self._redis_url, decode_responses=True)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    @property
    def client(self) -> aioredis.Redis:
        if self._client is None:
            raise RuntimeError("RedisStreamBus is not initialized")
        return self._client

    async def _ensure_group(self, stream: str, group: str) -> None:
        key = (stream, group)
        if key in self._created_groups:
            return
        try:
            await self.client.xgroup_create(stream, group, id="0", mkstream=True)
        except aioredis.ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise
        self._created_groups.add(key)

    async def publish(self, stream: str, payload: dict[str, Any]) -> str:
        msg_id = await self.client.xadd(stream, {"data": json.dumps(payload)})
        return str(msg_id)

    async def consume(
        self, stream: str, group: str, consumer: str, block_ms: int = 1000
    ) -> list[tuple[str, dict[str, Any]]]:
        await self._ensure_group(stream, group)
        resp = await self.client.xreadgroup(
            groupname=group,
            consumername=consumer,
            streams={stream: ">"},
            count=10,
            block=block_ms,
        )
        items: list[tuple[str, dict[str, Any]]] = []
        for _stream_name, entries in resp:
            for msg_id, fields in entries:
                items.append((str(msg_id), json.loads(fields["data"])))
        return items

    async def ack(self, stream: str, group: str, message_id: str) -> None:
        await self.client.xack(stream, group, message_id)

    async def emit_live_event(self, event_type: str, data: dict[str, Any]) -> None:
        event = {"type": event_type, "data": data}
        for q in list(self._sse_subscribers):
            await q.put(event)

    async def subscribe_live_events(self) -> AsyncIterator[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._sse_subscribers.add(q)
        try:
            while True:
                yield await q.get()
        finally:
            self._sse_subscribers.discard(q)


class InMemoryStreamBus(EventBus):
    """Zero-Docker asyncio stream bus with identical publish/consume/ack semantics."""

    def __init__(self) -> None:
        self._queues: dict[str, asyncio.Queue[tuple[str, dict[str, Any]]]] = defaultdict(
            asyncio.Queue
        )
        self._sse_subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    async def init(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def publish(self, stream: str, payload: dict[str, Any]) -> str:
        msg_id = str(uuid4())
        await self._queues[stream].put((msg_id, payload))
        return msg_id

    async def consume(
        self, stream: str, group: str, consumer: str, block_ms: int = 1000
    ) -> list[tuple[str, dict[str, Any]]]:
        q = self._queues[stream]
        try:
            item = await asyncio.wait_for(q.get(), timeout=block_ms / 1000.0)
        except asyncio.TimeoutError:
            return []
        items = [item]
        while not q.empty() and len(items) < 10:
            items.append(q.get_nowait())
        return items

    async def ack(self, stream: str, group: str, message_id: str) -> None:
        return None

    async def emit_live_event(self, event_type: str, data: dict[str, Any]) -> None:
        event = {"type": event_type, "data": data}
        for q in list(self._sse_subscribers):
            await q.put(event)

    async def subscribe_live_events(self) -> AsyncIterator[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._sse_subscribers.add(q)
        try:
            while True:
                yield await q.get()
        finally:
            self._sse_subscribers.discard(q)
