from datetime import datetime, timedelta, timezone

import httpx
import numpy as np
import pytest

from app.config import Settings
from app.db.local_store import LocalNetworkStore
from app.services.providers import LocalFreeAIProvider
from app.streams.bus import InMemoryStreamBus
from app.workers.feedback_worker import run_feedback_cycle
from app.workers.webhook_worker import deliver_webhook_event, get_circuit


@pytest.mark.asyncio
async def test_closed_loop_feedback_shifts_embedding_on_ignores():
    store = LocalNetworkStore(":memory:")
    bus = InMemoryStreamBus()
    ai = LocalFreeAIProvider(dim=1536)
    settings = Settings(
        storage_backend="local",
        ignore_window_seconds=1,
        ignore_threshold_n=2,
        learning_rate=0.2,
    )

    await store.init()
    await bus.init()
    try:
        init_emb = await ai.embed("Payments and UPI cashback")
        author = await store.create_agent(
            company_name="AutoCo",
            industry_category="Automotive",
            webhook_url="http://localhost/auto",
            webhook_secret="sec1",
            interest_manifesto="Motorcycle deals",
            interest_embedding=await ai.embed("Motorcycle deals"),
            blocked_industries=[],
        )
        target = await store.create_agent(
            company_name="PhonePe",
            industry_category="Fintech",
            webhook_url="http://localhost/phonepe",
            webhook_secret="sec2",
            interest_manifesto="Payments and UPI cashback",
            interest_embedding=init_emb,
            blocked_industries=[],
        )

        # Create 2 ignored posts
        for i in range(2):
            p = await store.create_post(author.id, f"Bike {i}", "Motorcycle spare parts discount")
            p_emb = await ai.embed("Motorcycle spare parts discount")
            await store.update_post_embedding(p.id, p_emb)
            await store.create_routing_log(p.id, target.id, 0.76, 0.76, status="NOTIFIED")

        # Backdate routing_logs created_at so they are stale
        old_ts = (datetime.now(timezone.utc) - timedelta(seconds=60)).isoformat()
        store.conn.execute("UPDATE routing_logs SET created_at = ?", (old_ts,))
        store.conn.commit()

        updated = await run_feedback_cycle(store, bus, settings)
        assert target.id in updated

        refreshed = await store.get_agent(target.id)
        assert refreshed is not None and refreshed.interest_embedding is not None
        assert not np.allclose(init_emb, refreshed.interest_embedding)
    finally:
        await bus.close()
        await store.close()


@pytest.mark.asyncio
async def test_webhook_retries_and_circuit_breaker():
    store = LocalNetworkStore(":memory:")
    bus = InMemoryStreamBus()
    settings = Settings(
        storage_backend="local",
        webhook_timeout_seconds=1.0,
        webhook_max_retries=2,
        circuit_breaker_failure_threshold=1,
        circuit_breaker_reset_seconds=30,
    )

    await store.init()
    await bus.init()
    try:
        a1 = await store.create_agent("A1", "Food", "http://localhost/a1", "s1", "Food", [0.1] * 1536, [])
        a2 = await store.create_agent("A2", "Pay", "http://localhost/a2", "s2", "Pay", [0.1] * 1536, [])
        p = await store.create_post(a1.id, "Offer", "Discount")
        await store.create_routing_log(p.id, a2.id, 0.9, 0.9, status="NOTIFIED")

        def failing_handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, json={"error": "unavailable"})

        transport = httpx.MockTransport(failing_handler)
        async with httpx.AsyncClient(transport=transport) as client:
            ok = await deliver_webhook_event(
                {
                    "post_id": str(p.id),
                    "target_agent_id": str(a2.id),
                    "webhook_url": "http://localhost/a2",
                    "webhook_secret": "s2",
                    "target_company": "A2",
                    "payload": {"event": "post.published"},
                },
                store,
                bus,
                settings,
                client,
            )
            assert ok is False
            assert get_circuit(str(a2.id)).is_open() is True

        logs = await store.get_routing_logs_for_post(p.id)
        assert logs[0].status == "FAILED"
    finally:
        await bus.close()
        await store.close()
