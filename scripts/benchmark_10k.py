import asyncio
import time
from uuid import uuid4

import numpy as np

from app.config import get_settings
from app.db.postgres_store import PostgresNetworkStore


async def main() -> None:
    settings = get_settings()
    store = PostgresNetworkStore(settings.database_url)
    await store.init()

    rng = np.random.default_rng(42)
    industries = [
        "Payments & Fintech",
        "Food Delivery",
        "E-Commerce & Retail",
        "Banking",
        "Automotive",
        "Travel & Hospitality",
    ]
    benchmark_ids: list = []

    print("Seeding 10,000 synthetic agents into PostgreSQL + pgvector HNSW...")
    t_seed = time.perf_counter()
    vecs = rng.normal(size=(10000, settings.embedding_dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    records = [
        (
            f"BenchAgent-{i}",
            industries[i % len(industries)],
            f"http://127.0.0.1:9999/wh/{i}",
            f"sec_{i}",
            f"Synthetic enterprise manifesto {i} in {industries[i % len(industries)]}",
            vecs[i].tolist(),
            ["Automotive"] if i % 5 == 0 else [],
        )
        for i in range(10000)
    ]

    async with store.pool.acquire() as conn:
        async with conn.transaction():
            await conn.executemany(
                """
                INSERT INTO agents (
                    company_name, industry_category, webhook_url, webhook_secret,
                    interest_manifesto, interest_embedding, blocked_industries
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7)
                """,
                records,
            )
        rows = await conn.fetch("SELECT id FROM agents WHERE company_name LIKE 'BenchAgent-%'")
        benchmark_ids = [r["id"] for r in rows]

    print(f"Seeded 10,000 agents in {(time.perf_counter() - t_seed):.2f}s")

    query_vec = vecs[0].tolist()
    author_id = uuid4()
    s1_times: list[float] = []
    s2_times: list[float] = []

    for _ in range(20):
        t1 = time.perf_counter()
        eligible = await store.stage1_eligible_agent_ids(author_id, "Food Delivery")
        s1_times.append((time.perf_counter() - t1) * 1000.0)

        t2 = time.perf_counter()
        await store.stage2_ann_search(
            query_vec,
            eligible,
            top_k=50,
            author_agent_id=author_id,
            author_industry="Food Delivery",
        )
        s2_times.append((time.perf_counter() - t2) * 1000.0)

    print(
        f"Stage 1 (SQL Guardrails, N=10,000 -> {len(eligible)}): "
        f"p50={np.percentile(s1_times, 50):.2f}ms, p95={np.percentile(s1_times, 95):.2f}ms"
    )
    print(
        f"Stage 2 (pgvector HNSW ANN, Top-50): "
        f"p50={np.percentile(s2_times, 50):.2f}ms, p95={np.percentile(s2_times, 95):.2f}ms"
    )

    # Clean up synthetic benchmark agents so only real demo agents remain
    async with store.pool.acquire() as conn:
        await conn.execute("DELETE FROM agents WHERE id = ANY($1::uuid[])", benchmark_ids)
    print("Cleaned up 10,000 benchmark agents.")
    await store.close()


if __name__ == "__main__":
    asyncio.run(main())
