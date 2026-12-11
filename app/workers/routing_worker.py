import asyncio
import logging
import time
from typing import Any
from uuid import UUID

from app.config import Settings, get_settings
from app.db.models import RoutingStageMetrics
from app.db.postgres_store import PostgresNetworkStore
from app.db.store import NetworkStore
from app.security.guardrails import sanitize_post
from app.services.providers import AIProvider, create_ai_provider
from app.streams.bus import EventBus, RedisStreamBus

logger = logging.getLogger("asama.routing_worker")

STREAM_POSTS = "stream:posts"
STREAM_WEBHOOKS = "stream:webhooks"
GROUP_ROUTING = "routing-workers"


async def process_post_event(
    payload: dict[str, Any],
    store: NetworkStore,
    bus: EventBus,
    ai: AIProvider,
    settings: Settings,
) -> RoutingStageMetrics:
    """Execute the 3-stage semantic relevance routing pipeline for a single post."""
    t_total_start = time.perf_counter()
    post_id = UUID(payload["post_id"])
    post = await store.get_post(post_id)
    if not post:
        raise ValueError(f"Post {post_id} not found")

    author = await store.get_agent(post.author_agent_id)
    if not author:
        raise ValueError(f"Author agent {post.author_agent_id} not found")

    total_agents = await store.count_all_agents()

    # 0. Pre-routing Prompt Injection & Content Moderation Guardrail (regex + neural)
    guard = sanitize_post(post.title, post.content)
    if guard.allowed:
        ai_allowed, ai_reason = await ai.moderate_post(post.title, post.content)
        if not ai_allowed:
            guard.allowed = False
            guard.reason = ai_reason or "Blocked by AI safety guardrail"
    if not guard.allowed:
        await store.adjust_trust_score(author.id, -0.3)
        total_ms = (time.perf_counter() - t_total_start) * 1000.0
        metrics = RoutingStageMetrics(
            post_id=post.id,
            total_agents=total_agents,
            stage1_eligible=0,
            stage1_ms=0.0,
            stage2_candidates=0,
            stage2_ms=0.0,
            stage3_notified=0,
            stage3_ms=0.0,
            total_routing_ms=round(total_ms, 2),
            blocked_by_guardrail=True,
            guardrail_reason=guard.reason,
        )
        await bus.emit_live_event(
            "guardrail.blocked",
            {
                "post_id": str(post.id),
                "author_company": author.company_name,
                "title": post.title,
                "reason": guard.reason,
                "metrics": metrics.model_dump(mode="json"),
            },
        )
        return metrics

    # Compute & store post embedding
    post_text = f"{post.title}\n{post.content}"
    post_embedding = await ai.embed(post_text)
    await store.update_post_embedding(post.id, post_embedding)

    # Stage 1: Fast SQL Metadata Guardrails (< 2ms target)
    t1 = time.perf_counter()
    eligible_ids = await store.stage1_eligible_agent_ids(
        author_agent_id=author.id,
        author_industry=author.industry_category,
    )
    stage1_ms = (time.perf_counter() - t1) * 1000.0

    # Stage 2: Dense Vector ANN Search (< 15ms target, Top K = 50)
    t2 = time.perf_counter()
    ann_candidates = await store.stage2_ann_search(
        post_embedding=post_embedding,
        eligible_ids=eligible_ids,
        top_k=settings.ann_top_k,
        author_agent_id=author.id,
        author_industry=author.industry_category,
    )
    stage2_ms = (time.perf_counter() - t2) * 1000.0

    # Stage 3: High-Precision Reranker / Fast LLM Judge (< 100ms target, >= 0.75, <= 5)
    t3 = time.perf_counter()
    notified_targets: list[dict[str, Any]] = []
    if ann_candidates:
        manifestos = [agent.interest_manifesto for agent, _ in ann_candidates]
        rerank_scores = await ai.rerank(post_text, manifestos)

        scored = [
            (agent, vec_score, r_score)
            for (agent, vec_score), r_score in zip(ann_candidates, rerank_scores)
            if r_score >= settings.rerank_threshold
        ]
        scored.sort(key=lambda x: x[2], reverse=True)
        final_targets = scored[: settings.max_notified_agents]

        for agent, vec_score, r_score in final_targets:
            await store.create_routing_log(
                post_id=post.id,
                target_agent_id=agent.id,
                vector_score=round(vec_score, 4),
                rerank_score=round(r_score, 4),
                status="NOTIFIED",
            )
            await bus.publish(
                STREAM_WEBHOOKS,
                {
                    "post_id": str(post.id),
                    "target_agent_id": str(agent.id),
                    "webhook_url": agent.webhook_url,
                    "webhook_secret": agent.webhook_secret,
                    "target_company": agent.company_name,
                    "payload": {
                        "event": "post.published",
                        "post_id": str(post.id),
                        "author_agent_id": str(author.id),
                        "author_company": author.company_name,
                        "author_industry": author.industry_category,
                        "title": post.title,
                        "content": post.content,
                        "vector_score": round(vec_score, 4),
                        "rerank_score": round(r_score, 4),
                    },
                },
            )
            notified_targets.append(
                {
                    "agent_id": str(agent.id),
                    "company": agent.company_name,
                    "industry": agent.industry_category,
                    "vector_score": round(vec_score, 4),
                    "rerank_score": round(r_score, 4),
                }
            )
    stage3_ms = (time.perf_counter() - t3) * 1000.0
    total_ms = (time.perf_counter() - t_total_start) * 1000.0

    metrics = RoutingStageMetrics(
        post_id=post.id,
        total_agents=total_agents,
        stage1_eligible=len(eligible_ids),
        stage1_ms=round(stage1_ms, 2),
        stage2_candidates=len(ann_candidates),
        stage2_ms=round(stage2_ms, 2),
        stage3_notified=len(notified_targets),
        stage3_ms=round(stage3_ms, 2),
        total_routing_ms=round(total_ms, 2),
    )

    await bus.emit_live_event(
        "routing.completed",
        {
            "post_id": str(post.id),
            "author_company": author.company_name,
            "title": post.title,
            "notified_targets": notified_targets,
            "metrics": metrics.model_dump(mode="json"),
        },
    )
    return metrics


async def run_routing_loop(
    store: NetworkStore,
    bus: EventBus,
    ai: AIProvider,
    settings: Settings,
    consumer_name: str = "routing-1",
) -> None:
    logger.info("Routing worker started (%s)", consumer_name)
    while True:
        try:
            messages = await bus.consume(STREAM_POSTS, GROUP_ROUTING, consumer_name, block_ms=500)
            for msg_id, payload in messages:
                try:
                    await process_post_event(payload, store, bus, ai, settings)
                except Exception as exc:
                    logger.exception("Error routing post event %s: %s", msg_id, exc)
                finally:
                    await bus.ack(STREAM_POSTS, GROUP_ROUTING, msg_id)
        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.exception("Routing loop error: %s", exc)
            await asyncio.sleep(1.0)


async def _main() -> None:
    settings = get_settings()
    store = PostgresNetworkStore(settings.database_url)
    bus = RedisStreamBus(settings.redis_url)
    ai = create_ai_provider(settings)
    await store.init()
    await bus.init()
    try:
        await run_routing_loop(store, bus, ai, settings)
    finally:
        await bus.close()
        await store.close()


if __name__ == "__main__":
    asyncio.run(_main())
