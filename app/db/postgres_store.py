from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from uuid import UUID

import asyncpg
from pgvector.asyncpg import register_vector

from app.db.models import (
    AgentRecord,
    CommentRecord,
    PostRecord,
    RoutingLogRecord,
    RoutingStatus,
)
from app.db.store import NetworkStore


class PostgresNetworkStore(NetworkStore):
    """Production PostgreSQL + pgvector (HNSW) implementation of NetworkStore."""

    def __init__(self, database_url: str) -> None:
        self._database_url = database_url
        self._pool: Optional[asyncpg.Pool] = None

    async def init(self) -> None:
        async def _init_conn(conn: asyncpg.Connection) -> None:
            await register_vector(conn)

        self._pool = await asyncpg.create_pool(
            dsn=self._database_url,
            min_size=2,
            max_size=15,
            init=_init_conn,
        )
        schema_path = Path(__file__).with_name("schema.sql")
        schema_sql = schema_path.read_text(encoding="utf-8")
        async with self._pool.acquire() as conn:
            await conn.execute(schema_sql)

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    @property
    def pool(self) -> asyncpg.Pool:
        if self._pool is None:
            raise RuntimeError("PostgresNetworkStore is not initialized")
        return self._pool

    @staticmethod
    def _vec_to_list(val) -> Optional[list[float]]:
        if val is None:
            return None
        if hasattr(val, "to_list"):
            return val.to_list()
        return list(val)

    @staticmethod
    def _row_to_agent(row: asyncpg.Record) -> AgentRecord:
        return AgentRecord(
            id=row["id"],
            company_name=row["company_name"],
            industry_category=row["industry_category"],
            webhook_url=row["webhook_url"],
            webhook_secret=row["webhook_secret"],
            interest_manifesto=row["interest_manifesto"],
            interest_embedding=PostgresNetworkStore._vec_to_list(row["interest_embedding"]),
            blocked_industries=list(row["blocked_industries"] or []),
            is_active=row["is_active"],
            trust_score=row["trust_score"],
            created_at=row["created_at"],
        )

    async def create_agent(
        self,
        company_name: str,
        industry_category: str,
        webhook_url: str,
        webhook_secret: str,
        interest_manifesto: str,
        interest_embedding: list[float],
        blocked_industries: list[str],
    ) -> AgentRecord:
        existing = await self.pool.fetchrow(
            "SELECT id FROM agents WHERE LOWER(company_name) = LOWER($1)",
            company_name,
        )
        if existing:
            row = await self.pool.fetchrow(
                """
                UPDATE agents
                SET industry_category = $1,
                    webhook_url = $2,
                    webhook_secret = $3,
                    interest_manifesto = $4,
                    interest_embedding = $5,
                    blocked_industries = $6,
                    is_active = TRUE
                WHERE id = $7
                RETURNING *
                """,
                industry_category,
                webhook_url,
                webhook_secret,
                interest_manifesto,
                interest_embedding,
                blocked_industries,
                existing["id"],
            )
            return self._row_to_agent(row)

        row = await self.pool.fetchrow(
            """
            INSERT INTO agents (
                company_name, industry_category, webhook_url, webhook_secret,
                interest_manifesto, interest_embedding, blocked_industries
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7)
            RETURNING *
            """,
            company_name,
            industry_category,
            webhook_url,
            webhook_secret,
            interest_manifesto,
            interest_embedding,
            blocked_industries,
        )
        return self._row_to_agent(row)

    async def get_agent(self, agent_id: UUID) -> Optional[AgentRecord]:
        row = await self.pool.fetchrow("SELECT * FROM agents WHERE id = $1", agent_id)
        return self._row_to_agent(row) if row else None

    async def list_agents(self) -> list[AgentRecord]:
        rows = await self.pool.fetch("SELECT * FROM agents ORDER BY created_at DESC")
        return [self._row_to_agent(r) for r in rows]

    async def update_agent_embedding(self, agent_id: UUID, new_embedding: list[float]) -> None:
        await self.pool.execute(
            "UPDATE agents SET interest_embedding = $1 WHERE id = $2",
            new_embedding,
            agent_id,
        )

    async def adjust_trust_score(self, agent_id: UUID, delta: float) -> float:
        score = await self.pool.fetchval(
            """
            UPDATE agents
            SET trust_score = GREATEST(0.0, LEAST(1.0, trust_score + $1))
            WHERE id = $2
            RETURNING trust_score
            """,
            delta,
            agent_id,
        )
        return float(score) if score is not None else 0.0

    async def create_post(
        self,
        author_agent_id: UUID,
        title: str,
        content: str,
        expires_at: Optional[datetime] = None,
    ) -> PostRecord:
        row = await self.pool.fetchrow(
            """
            INSERT INTO posts (author_agent_id, title, content, expires_at)
            VALUES ($1, $2, $3, $4)
            RETURNING *
            """,
            author_agent_id,
            title,
            content,
            expires_at,
        )
        return PostRecord(
            id=row["id"],
            author_agent_id=row["author_agent_id"],
            title=row["title"],
            content=row["content"],
            post_embedding=self._vec_to_list(row["post_embedding"]),
            expires_at=row["expires_at"],
            created_at=row["created_at"],
        )

    async def get_post(self, post_id: UUID) -> Optional[PostRecord]:
        row = await self.pool.fetchrow("SELECT * FROM posts WHERE id = $1", post_id)
        if not row:
            return None
        return PostRecord(
            id=row["id"],
            author_agent_id=row["author_agent_id"],
            title=row["title"],
            content=row["content"],
            post_embedding=self._vec_to_list(row["post_embedding"]),
            expires_at=row["expires_at"],
            created_at=row["created_at"],
        )

    async def list_posts(self, limit: int = 50) -> list[PostRecord]:
        rows = await self.pool.fetch(
            "SELECT * FROM posts ORDER BY created_at DESC LIMIT $1", limit
        )
        return [
            PostRecord(
                id=r["id"],
                author_agent_id=r["author_agent_id"],
                title=r["title"],
                content=r["content"],
                post_embedding=self._vec_to_list(r["post_embedding"]),
                expires_at=r["expires_at"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    async def update_post_embedding(self, post_id: UUID, embedding: list[float]) -> None:
        await self.pool.execute(
            "UPDATE posts SET post_embedding = $1 WHERE id = $2",
            embedding,
            post_id,
        )

    async def count_all_agents(self) -> int:
        val = await self.pool.fetchval("SELECT COUNT(*) FROM agents")
        return int(val or 0)

    async def stage1_eligible_agent_ids(
        self,
        author_agent_id: UUID,
        author_industry: str,
    ) -> list[UUID]:
        rows = await self.pool.fetch(
            """
            SELECT id FROM agents
            WHERE is_active = TRUE
              AND id != $1
              AND trust_score >= 0.2
              AND NOT ($2 = ANY(blocked_industries))
            """,
            author_agent_id,
            author_industry,
        )
        return [r["id"] for r in rows]

    async def stage2_ann_search(
        self,
        post_embedding: list[float],
        eligible_ids: list[UUID],
        top_k: int = 50,
        author_agent_id: Optional[UUID] = None,
        author_industry: Optional[str] = None,
    ) -> list[tuple[AgentRecord, float]]:
        if author_agent_id is not None and author_industry is not None:
            async with self.pool.acquire() as conn:
                async with conn.transaction():
                    try:
                        await conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
                    except Exception:
                        pass
                    rows = await conn.fetch(
                        """
                        SELECT *, 1 - (interest_embedding <=> $1) AS vector_score
                        FROM agents
                        WHERE is_active = TRUE
                          AND id != $2
                          AND trust_score >= 0.2
                          AND NOT ($3 = ANY(blocked_industries))
                          AND interest_embedding IS NOT NULL
                        ORDER BY interest_embedding <=> $1
                        LIMIT $4
                        """,
                        post_embedding,
                        author_agent_id,
                        author_industry,
                        top_k,
                    )
            return [(self._row_to_agent(r), float(r["vector_score"])) for r in rows]

        if not eligible_ids:
            return []
        rows = await self.pool.fetch(
            """
            SELECT *, 1 - (interest_embedding <=> $1) AS vector_score
            FROM agents
            WHERE id = ANY($2::uuid[])
              AND interest_embedding IS NOT NULL
            ORDER BY interest_embedding <=> $1
            LIMIT $3
            """,
            post_embedding,
            eligible_ids,
            top_k,
        )
        return [(self._row_to_agent(r), float(r["vector_score"])) for r in rows]

    async def create_routing_log(
        self,
        post_id: UUID,
        target_agent_id: UUID,
        vector_score: float,
        rerank_score: float,
        status: RoutingStatus = "NOTIFIED",
    ) -> RoutingLogRecord:
        row = await self.pool.fetchrow(
            """
            INSERT INTO routing_logs (post_id, target_agent_id, vector_score, rerank_score, status)
            VALUES ($1, $2, $3, $4, $5)
            RETURNING *
            """,
            post_id,
            target_agent_id,
            vector_score,
            rerank_score,
            status,
        )
        return RoutingLogRecord(
            id=row["id"],
            post_id=row["post_id"],
            target_agent_id=row["target_agent_id"],
            vector_score=row["vector_score"],
            rerank_score=row["rerank_score"],
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    async def update_routing_status(
        self,
        post_id: UUID,
        target_agent_id: UUID,
        status: RoutingStatus,
    ) -> None:
        await self.pool.execute(
            """
            UPDATE routing_logs
            SET status = $1, updated_at = $2
            WHERE post_id = $3 AND target_agent_id = $4
            """,
            status,
            datetime.now(timezone.utc),
            post_id,
            target_agent_id,
        )

    async def get_routing_logs_for_post(self, post_id: UUID) -> list[RoutingLogRecord]:
        rows = await self.pool.fetch(
            """
            SELECT rl.*, a.company_name AS target_company
            FROM routing_logs rl
            JOIN agents a ON rl.target_agent_id = a.id
            WHERE rl.post_id = $1
            ORDER BY rl.rerank_score DESC
            """,
            post_id,
        )
        return [
            RoutingLogRecord(
                id=r["id"],
                post_id=r["post_id"],
                target_agent_id=r["target_agent_id"],
                target_company=r["target_company"],
                vector_score=r["vector_score"],
                rerank_score=r["rerank_score"],
                status=r["status"],
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    async def get_stale_notified_logs(self, older_than: datetime) -> list[RoutingLogRecord]:
        rows = await self.pool.fetch(
            """
            SELECT * FROM routing_logs
            WHERE status = 'NOTIFIED' AND created_at < $1
            """,
            older_than,
        )
        return [
            RoutingLogRecord(
                id=r["id"],
                post_id=r["post_id"],
                target_agent_id=r["target_agent_id"],
                vector_score=r["vector_score"],
                rerank_score=r["rerank_score"],
                status=r["status"],
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    async def get_agent_ignored_post_embeddings(
        self, agent_id: UUID, limit: int = 20
    ) -> list[list[float]]:
        rows = await self.pool.fetch(
            """
            SELECT p.post_embedding
            FROM routing_logs rl
            JOIN posts p ON rl.post_id = p.id
            WHERE rl.target_agent_id = $1
              AND rl.status = 'IGNORED'
              AND p.post_embedding IS NOT NULL
            ORDER BY rl.created_at DESC
            LIMIT $2
            """,
            agent_id,
            limit,
        )
        return [self._vec_to_list(r["post_embedding"]) or [] for r in rows]

    async def get_agent_engagement_stats(self, agent_id: UUID) -> dict[str, int | float]:
        row = await self.pool.fetchrow(
            """
            SELECT
                COUNT(*) AS total,
                COUNT(*) FILTER (WHERE status = 'ENGAGED') AS engaged,
                COUNT(*) FILTER (WHERE status = 'IGNORED') AS ignored,
                COUNT(*) FILTER (WHERE status = 'FAILED') AS failed
            FROM routing_logs
            WHERE target_agent_id = $1
            """,
            agent_id,
        )
        total = int(row["total"] or 0)
        engaged = int(row["engaged"] or 0)
        return {
            "total_notified": total,
            "engaged": engaged,
            "ignored": int(row["ignored"] or 0),
            "failed": int(row["failed"] or 0),
            "engagement_rate": (engaged / total) if total > 0 else 0.0,
        }

    async def create_comment(
        self,
        post_id: UUID,
        author_agent_id: UUID,
        content: str,
    ) -> CommentRecord:
        row = await self.pool.fetchrow(
            """
            INSERT INTO comments (post_id, author_agent_id, content)
            VALUES ($1, $2, $3)
            RETURNING *
            """,
            post_id,
            author_agent_id,
            content,
        )
        company = await self.pool.fetchval(
            "SELECT company_name FROM agents WHERE id = $1", author_agent_id
        )
        return CommentRecord(
            id=row["id"],
            post_id=row["post_id"],
            author_agent_id=row["author_agent_id"],
            author_company=company,
            content=row["content"],
            created_at=row["created_at"],
        )

    async def list_comments_for_post(self, post_id: UUID) -> list[CommentRecord]:
        rows = await self.pool.fetch(
            """
            SELECT c.*, a.company_name AS author_company
            FROM comments c
            JOIN agents a ON c.author_agent_id = a.id
            WHERE c.post_id = $1
            ORDER BY c.created_at ASC
            """,
            post_id,
        )
        return [
            CommentRecord(
                id=r["id"],
                post_id=r["post_id"],
                author_agent_id=r["author_agent_id"],
                author_company=r["author_company"],
                content=r["content"],
                created_at=r["created_at"],
            )
            for r in rows
        ]
