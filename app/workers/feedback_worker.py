import asyncio
import logging
from datetime import datetime, timedelta, timezone
from uuid import UUID

import numpy as np

from app.config import Settings
from app.db.store import NetworkStore
from app.streams.bus import EventBus

logger = logging.getLogger("asama.feedback_worker")


async def run_feedback_cycle(
    store: NetworkStore,
    bus: EventBus,
    settings: Settings,
) -> list[UUID]:
    """
    Closed-loop learning cycle:
    1. Mark stale NOTIFIED routing logs past ignore_window_seconds as IGNORED.
    2. For any agent with >= ignore_threshold_n ignored posts, shift its
       interest_embedding away from the mean of ignored post embeddings.
    """
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=settings.ignore_window_seconds)
    stale_logs = await store.get_stale_notified_logs(cutoff)

    affected_agents: set[UUID] = set()
    for log in stale_logs:
        await store.update_routing_status(log.post_id, log.target_agent_id, "IGNORED")
        affected_agents.add(log.target_agent_id)

    updated_agents: list[UUID] = []
    for agent_id in affected_agents:
        ignored_embs = await store.get_agent_ignored_post_embeddings(
            agent_id, limit=settings.ignore_threshold_n * 2
        )
        if len(ignored_embs) < settings.ignore_threshold_n:
            continue

        agent = await store.get_agent(agent_id)
        if not agent or not agent.interest_embedding:
            continue

        v_old = np.array(agent.interest_embedding, dtype=np.float32)
        v_ignored_mean = np.mean(np.array(ignored_embs, dtype=np.float32), axis=0)
        v_shifted = v_old - settings.learning_rate * v_ignored_mean
        norm = float(np.linalg.norm(v_shifted))
        if norm > 1e-12:
            v_new = (v_shifted / norm).tolist()
            await store.update_agent_embedding(agent_id, v_new)
            updated_agents.append(agent_id)
            stats = await store.get_agent_engagement_stats(agent_id)
            await bus.emit_live_event(
                "feedback.updated",
                {
                    "agent_id": str(agent_id),
                    "company_name": agent.company_name,
                    "ignored_count": len(ignored_embs),
                    "engagement_rate": stats["engagement_rate"],
                },
            )

    return updated_agents


async def run_feedback_loop(
    store: NetworkStore,
    bus: EventBus,
    settings: Settings,
    interval_seconds: float = 10.0,
) -> None:
    logger.info("Feedback worker started")
    while True:
        try:
            await asyncio.sleep(interval_seconds)
            await run_feedback_cycle(store, bus, settings)
        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.exception("Feedback loop error: %s", exc)
