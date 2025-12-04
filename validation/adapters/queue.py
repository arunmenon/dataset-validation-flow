"""Queue adapters (Redis RQ, NATS stub)."""

from __future__ import annotations

import json
from typing import Any, Dict, Generator, Iterable, Optional


class QueueAdapter:
    """Minimal queue interface."""

    def enqueue(self, payload: Dict[str, Any]) -> None:
        raise NotImplementedError

    def consume(self) -> Iterable[Dict[str, Any]]:
        raise NotImplementedError


class RedisRQAdapter(QueueAdapter):
    """Wraps RQ queue."""

    def __init__(self, redis_url: str, queue_name: str = "validation_queue") -> None:
        import redis  # type: ignore
        import rq  # type: ignore

        self.redis = redis.from_url(redis_url)
        self.queue = rq.Queue(queue_name, connection=self.redis)

    def enqueue(self, payload: Dict[str, Any]) -> None:
        self.queue.enqueue(lambda x: x, payload)  # simple passthrough job

    def consume(self) -> Iterable[Dict[str, Any]]:
        import rq  # type: ignore

        worker = rq.SimpleWorker([self.queue], connection=self.redis, job_class=rq.job.Job)
        for job in worker.work(burst=True):
            yield job.args[0]


class NatsAdapter(QueueAdapter):
    """
    NATS JetStream stub adapter.
    Implement publish/subscribe with nats-py if using NATS.
    """

    def __init__(self, nats_url: str, subject: str, durable: Optional[str] = None) -> None:
        self.nats_url = nats_url
        self.subject = subject
        self.durable = durable
        self._nc = None  # lazy connect

    async def _connect(self):
        if self._nc:
            return self._nc
        from nats.aio.client import Client as NATS  # type: ignore

        nc = NATS()
        await nc.connect(servers=[self.nats_url])
        self._nc = nc
        return nc

    async def enqueue_async(self, payload: Dict[str, Any]) -> None:
        nc = await self._connect()
        await nc.publish(self.subject, json.dumps(payload).encode("utf-8"))

    async def consume_async(self) -> Generator[Dict[str, Any], None, None]:
        nc = await self._connect()
        js = nc.jetstream()
        sub = await js.pull_subscribe(self.subject, durable=self.durable or "validation_worker")
        while True:
            msgs = await sub.fetch(1, timeout=1)
            for msg in msgs:
                data = json.loads(msg.data.decode("utf-8"))
                yield data
                await msg.ack()

    # Synchronous wrappers (best-effort; requires asyncio loop externally)
    def enqueue(self, payload: Dict[str, Any]) -> None:
        import asyncio

        asyncio.run(self.enqueue_async(payload))

    def consume(self) -> Iterable[Dict[str, Any]]:
        import asyncio

        async def _runner():
            async for item in self.consume_async():
                yield item

        return asyncio.run(_runner())


def make_queue_adapter(cfg: Dict[str, Any]) -> QueueAdapter:
    backend = cfg.get("backend", "redis")
    if backend == "redis":
        return RedisRQAdapter(
            redis_url=cfg.get("redis_url", "redis://localhost:6379/0"),
            queue_name=cfg.get("queue_name", "validation_queue"),
        )
    if backend == "nats":
        return NatsAdapter(
            nats_url=cfg.get("nats_url", "nats://localhost:4222"),
            subject=cfg.get("subject", "validation.jobs"),
            durable=cfg.get("durable", "validation_worker"),
        )
    raise ValueError(f"Unsupported queue backend: {backend}")

