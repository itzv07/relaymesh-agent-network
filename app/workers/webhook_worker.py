import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import httpx

from app.config import Settings, get_settings
from app.db.postgres_store import PostgresNetworkStore
from app.db.store import NetworkStore
from app.security.guardrails import sign_webhook_payload
from app.streams.bus import EventBus, RedisStreamBus
from app.workers.routing_worker import STREAM_WEBHOOKS

logger = logging.getLogger("asama.webhook_worker")

GROUP_WEBHOOKS = "webhook-workers"


@dataclass
class CircuitState:
    failures: int = 0
    opened_until: float = 0.0

    def is_open(self) -> bool:
        return time.monotonic() < self.opened_until

    def record_success(self) -> None:
        self.failures = 0
        self.opened_until = 0.0

    def record_failure(self, threshold: int, reset_seconds: int) -> bool:
        self.failures += 1
        if self.failures >= threshold:
            self.opened_until = time.monotonic() + reset_seconds
            return True
        return False


_CIRCUITS: dict[str, CircuitState] = {}


def get_circuit(agent_id: str) -> CircuitState:
    if agent_id not in _CIRCUITS:
        _CIRCUITS[agent_id] = CircuitState()
    return _CIRCUITS[agent_id]


async def deliver_webhook_event(
    job: dict[str, Any],
    store: NetworkStore,
    bus: EventBus,
    settings: Settings,
    http_client: httpx.AsyncClient,
) -> bool:
    """Deliver a signed HMAC-SHA256 webhook with exponential backoff & circuit breaker."""
    post_id = UUID(job["post_id"])
    target_agent_id = UUID(job["target_agent_id"])
    webhook_url = job["webhook_url"]
    webhook_secret = job["webhook_secret"]
    target_company = job.get("target_company", str(target_agent_id))
    payload = job["payload"]

    circuit = get_circuit(str(target_agent_id))
    if circuit.is_open():
        await store.update_routing_status(post_id, target_agent_id, "FAILED")
        await bus.emit_live_event(
            "webhook.failed",
            {
                "post_id": str(post_id),
                "target_company": target_company,
                "reason": "Circuit breaker OPEN",
            },
        )
        return False

    body_bytes = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    last_error = ""
    for attempt in range(settings.webhook_max_retries):
        timestamp = int(time.time())
        signature = sign_webhook_payload(webhook_secret, timestamp, body_bytes)
        headers = {
            "Content-Type": "application/json",
            "X-Relay-Timestamp": str(timestamp),
            "X-Relay-Signature": signature,
        }
        try:
            resp = await http_client.post(
                webhook_url,
                content=body_bytes,
                headers=headers,
                timeout=settings.webhook_timeout_seconds,
            )
            if 200 <= resp.status_code < 300:
                circuit.record_success()
                await bus.emit_live_event(
                    "webhook.delivered",
                    {
                        "post_id": str(post_id),
                        "target_company": target_company,
                        "status_code": resp.status_code,
                        "attempt": attempt + 1,
                    },
                )
                return True
            last_error = f"HTTP {resp.status_code}"
        except Exception as exc:
            last_error = str(exc)

        if attempt < settings.webhook_max_retries - 1:
            await asyncio.sleep(0.25 * (2**attempt))

    opened = circuit.record_failure(
        settings.circuit_breaker_failure_threshold,
        settings.circuit_breaker_reset_seconds,
    )
    await store.update_routing_status(post_id, target_agent_id, "FAILED")
    await bus.emit_live_event(
        "webhook.failed",
        {
            "post_id": str(post_id),
            "target_company": target_company,
            "reason": f"{last_error} (circuit_opened={opened})",
        },
    )
    return False


async def run_webhook_loop(
    store: NetworkStore,
    bus: EventBus,
    settings: Settings,
    consumer_name: str = "webhook-1",
) -> None:
    logger.info("Webhook worker started (%s)", consumer_name)
    async with httpx.AsyncClient() as client:
        while True:
            try:
                messages = await bus.consume(
                    STREAM_WEBHOOKS, GROUP_WEBHOOKS, consumer_name, block_ms=500
                )
                if messages:
                    tasks = [
                        deliver_webhook_event(job, store, bus, settings, client)
                        for _, job in messages
                    ]
                    await asyncio.gather(*tasks, return_exceptions=True)
                    for msg_id, _ in messages:
                        await bus.ack(STREAM_WEBHOOKS, GROUP_WEBHOOKS, msg_id)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.exception("Webhook loop error: %s", exc)
                await asyncio.sleep(1.0)


async def _main() -> None:
    settings = get_settings()
    store = PostgresNetworkStore(settings.database_url)
    bus = RedisStreamBus(settings.redis_url)
    await store.init()
    await bus.init()
    try:
        await run_webhook_loop(store, bus, settings)
    finally:
        await bus.close()
        await store.close()


if __name__ == "__main__":
    asyncio.run(_main())
