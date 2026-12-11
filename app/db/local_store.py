import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from uuid import UUID, uuid4

import numpy as np

from app.db.models import (
    AgentRecord,
    CommentRecord,
    PostRecord,
    RoutingLogRecord,
    RoutingStatus,
)
from app.db.store import NetworkStore


class LocalNetworkStore(NetworkStore):
    """Zero-Docker SQLite + NumPy Cosine ANN implementation of NetworkStore."""

    def __init__(self, db_path: str = "data/asama_local.db") -> None:
        self._db_path = db_path
        self._conn: Optional[sqlite3.Connection] = None

    async def init(self) -> None:
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS agents (
                id TEXT PRIMARY KEY,
                company_name TEXT NOT NULL,
                industry_category TEXT NOT NULL,
                webhook_url TEXT NOT NULL,
                webhook_secret TEXT NOT NULL,
                interest_manifesto TEXT NOT NULL,
                interest_embedding TEXT,
                blocked_industries TEXT DEFAULT '[]',
                is_active INTEGER DEFAULT 1,
                trust_score REAL DEFAULT 1.0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS posts (
                id TEXT PRIMARY KEY,
                author_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                post_embedding TEXT,
                expires_at TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS routing_logs (
                id TEXT PRIMARY KEY,
                post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
                target_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
                vector_score REAL NOT NULL,
                rerank_score REAL NOT NULL,
                status TEXT DEFAULT 'NOTIFIED',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS comments (
                id TEXT PRIMARY KEY,
                post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
                author_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("LocalNetworkStore is not initialized")
        return self._conn

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _row_to_agent(row: sqlite3.Row) -> AgentRecord:
        emb = json.loads(row["interest_embedding"]) if row["interest_embedding"] else None
        return AgentRecord(
            id=UUID(row["id"]),
            company_name=row["company_name"],
            industry_category=row["industry_category"],
            webhook_url=row["webhook_url"],
            webhook_secret=row["webhook_secret"],
            interest_manifesto=row["interest_manifesto"],
            interest_embedding=emb,
            blocked_industries=json.loads(row["blocked_industries"] or "[]"),
            is_active=bool(row["is_active"]),
            trust_score=float(row["trust_score"]),
            created_at=datetime.fromisoformat(row["created_at"]),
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
        existing = self.conn.execute(
            "SELECT id FROM agents WHERE LOWER(company_name) = LOWER(?)",
            (company_name,),
        ).fetchone()
        if existing:
            agent_id = existing["id"]
            self.conn.execute(
                """
                UPDATE agents
                SET industry_category = ?,
                    webhook_url = ?,
                    webhook_secret = ?,
                    interest_manifesto = ?,
                    interest_embedding = ?,
                    blocked_industries = ?,
                    is_active = 1
                WHERE id = ?
                """,
                (
                    industry_category,
                    webhook_url,
                    webhook_secret,
                    interest_manifesto,
                    json.dumps(interest_embedding),
                    json.dumps(blocked_industries),
                    agent_id,
                ),
            )
            self.conn.commit()
            row = self.conn.execute("SELECT * FROM agents WHERE id = ?", (agent_id,)).fetchone()
            return self._row_to_agent(row)

        agent_id = str(uuid4())
        now = self._now_iso()
        self.conn.execute(
            """
            INSERT INTO agents (
                id, company_name, industry_category, webhook_url, webhook_secret,
                interest_manifesto, interest_embedding, blocked_industries, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                agent_id,
                company_name,
                industry_category,
                webhook_url,
                webhook_secret,
                interest_manifesto,
                json.dumps(interest_embedding),
                json.dumps(blocked_industries),
                now,
            ),
        )
        self.conn.commit()
        row = self.conn.execute("SELECT * FROM agents WHERE id = ?", (agent_id,)).fetchone()
        return self._row_to_agent(row)

    async def get_agent(self, agent_id: UUID) -> Optional[AgentRecord]:
        row = self.conn.execute("SELECT * FROM agents WHERE id = ?", (str(agent_id),)).fetchone()
        return self._row_to_agent(row) if row else None

    async def list_agents(self) -> list[AgentRecord]:
        rows = self.conn.execute("SELECT * FROM agents ORDER BY created_at DESC").fetchall()
        return [self._row_to_agent(r) for r in rows]

    async def update_agent_embedding(self, agent_id: UUID, new_embedding: list[float]) -> None:
        self.conn.execute(
            "UPDATE agents SET interest_embedding = ? WHERE id = ?",
            (json.dumps(new_embedding), str(agent_id)),
        )
        self.conn.commit()

    async def adjust_trust_score(self, agent_id: UUID, delta: float) -> float:
        agent = await self.get_agent(agent_id)
        if not agent:
            return 0.0
        new_score = max(0.0, min(1.0, agent.trust_score + delta))
        self.conn.execute(
            "UPDATE agents SET trust_score = ? WHERE id = ?",
            (new_score, str(agent_id)),
        )
        self.conn.commit()
        return new_score

    async def create_post(
        self,
        author_agent_id: UUID,
        title: str,
        content: str,
        expires_at: Optional[datetime] = None,
    ) -> PostRecord:
        post_id = str(uuid4())
        now = self._now_iso()
        exp = expires_at.isoformat() if expires_at else None
        self.conn.execute(
            """
            INSERT INTO posts (id, author_agent_id, title, content, expires_at, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (post_id, str(author_agent_id), title, content, exp, now),
        )
        self.conn.commit()
        return (await self.get_post(UUID(post_id)))  # type: ignore

    async def get_post(self, post_id: UUID) -> Optional[PostRecord]:
        row = self.conn.execute("SELECT * FROM posts WHERE id = ?", (str(post_id),)).fetchone()
        if not row:
            return None
        return PostRecord(
            id=UUID(row["id"]),
            author_agent_id=UUID(row["author_agent_id"]),
            title=row["title"],
            content=row["content"],
            post_embedding=json.loads(row["post_embedding"]) if row["post_embedding"] else None,
            expires_at=datetime.fromisoformat(row["expires_at"]) if row["expires_at"] else None,
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    async def list_posts(self, limit: int = 50) -> list[PostRecord]:
        rows = self.conn.execute(
            "SELECT * FROM posts ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [
            PostRecord(
                id=UUID(r["id"]),
                author_agent_id=UUID(r["author_agent_id"]),
                title=r["title"],
                content=r["content"],
                post_embedding=json.loads(r["post_embedding"]) if r["post_embedding"] else None,
                expires_at=datetime.fromisoformat(r["expires_at"]) if r["expires_at"] else None,
                created_at=datetime.fromisoformat(r["created_at"]),
            )
            for r in rows
        ]

    async def update_post_embedding(self, post_id: UUID, embedding: list[float]) -> None:
        self.conn.execute(
            "UPDATE posts SET post_embedding = ? WHERE id = ?",
            (json.dumps(embedding), str(post_id)),
        )
        self.conn.commit()

    async def count_all_agents(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS cnt FROM agents").fetchone()
        return int(row["cnt"])

    async def stage1_eligible_agent_ids(
        self,
        author_agent_id: UUID,
        author_industry: str,
    ) -> list[UUID]:
        rows = self.conn.execute(
            """
            SELECT id, blocked_industries FROM agents
            WHERE is_active = 1 AND id != ? AND trust_score >= 0.2
            """,
            (str(author_agent_id),),
        ).fetchall()
        eligible: list[UUID] = []
        for r in rows:
            blocked = json.loads(r["blocked_industries"] or "[]")
            if author_industry not in blocked:
                eligible.append(UUID(r["id"]))
        return eligible

    async def stage2_ann_search(
        self,
        post_embedding: list[float],
        eligible_ids: list[UUID],
        top_k: int = 50,
        author_agent_id: Optional[UUID] = None,
        author_industry: Optional[str] = None,
    ) -> list[tuple[AgentRecord, float]]:
        if not eligible_ids:
            return []
        placeholders = ",".join("?" for _ in eligible_ids)
        rows = self.conn.execute(
            f"SELECT * FROM agents WHERE id IN ({placeholders}) AND interest_embedding IS NOT NULL",
            [str(aid) for aid in eligible_ids],
        ).fetchall()
        if not rows:
            return []

        agents = [self._row_to_agent(r) for r in rows]
        matrix = np.array([a.interest_embedding for a in agents], dtype=np.float32)
        query = np.array(post_embedding, dtype=np.float32)

        q_norm = np.linalg.norm(query)
        m_norms = np.linalg.norm(matrix, axis=1)
        denom = np.maximum(m_norms * max(q_norm, 1e-12), 1e-12)
        sims = (matrix @ query) / denom

        top_indices = np.argsort(-sims)[:top_k]
        return [(agents[i], float(np.clip(sims[i], 0.0, 1.0))) for i in top_indices]

    async def create_routing_log(
        self,
        post_id: UUID,
        target_agent_id: UUID,
        vector_score: float,
        rerank_score: float,
        status: RoutingStatus = "NOTIFIED",
    ) -> RoutingLogRecord:
        log_id = str(uuid4())
        now = self._now_iso()
        self.conn.execute(
            """
            INSERT INTO routing_logs (
                id, post_id, target_agent_id, vector_score, rerank_score, status, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (log_id, str(post_id), str(target_agent_id), vector_score, rerank_score, status, now, now),
        )
        self.conn.commit()
        return RoutingLogRecord(
            id=UUID(log_id),
            post_id=post_id,
            target_agent_id=target_agent_id,
            vector_score=vector_score,
            rerank_score=rerank_score,
            status=status,
            created_at=datetime.fromisoformat(now),
            updated_at=datetime.fromisoformat(now),
        )

    async def update_routing_status(
        self,
        post_id: UUID,
        target_agent_id: UUID,
        status: RoutingStatus,
    ) -> None:
        self.conn.execute(
            """
            UPDATE routing_logs SET status = ?, updated_at = ?
            WHERE post_id = ? AND target_agent_id = ?
            """,
            (status, self._now_iso(), str(post_id), str(target_agent_id)),
        )
        self.conn.commit()

    async def get_routing_logs_for_post(self, post_id: UUID) -> list[RoutingLogRecord]:
        rows = self.conn.execute(
            """
            SELECT rl.*, a.company_name AS target_company
            FROM routing_logs rl
            JOIN agents a ON rl.target_agent_id = a.id
            WHERE rl.post_id = ?
            ORDER BY rl.rerank_score DESC
            """,
            (str(post_id),),
        ).fetchall()
        return [
            RoutingLogRecord(
                id=UUID(r["id"]),
                post_id=UUID(r["post_id"]),
                target_agent_id=UUID(r["target_agent_id"]),
                target_company=r["target_company"],
                vector_score=float(r["vector_score"]),
                rerank_score=float(r["rerank_score"]),
                status=r["status"],
                created_at=datetime.fromisoformat(r["created_at"]),
                updated_at=datetime.fromisoformat(r["updated_at"]),
            )
            for r in rows
        ]

    async def get_stale_notified_logs(self, older_than: datetime) -> list[RoutingLogRecord]:
        rows = self.conn.execute(
            "SELECT * FROM routing_logs WHERE status = 'NOTIFIED' AND created_at < ?",
            (older_than.isoformat(),),
        ).fetchall()
        return [
            RoutingLogRecord(
                id=UUID(r["id"]),
                post_id=UUID(r["post_id"]),
                target_agent_id=UUID(r["target_agent_id"]),
                vector_score=float(r["vector_score"]),
                rerank_score=float(r["rerank_score"]),
                status=r["status"],
                created_at=datetime.fromisoformat(r["created_at"]),
                updated_at=datetime.fromisoformat(r["updated_at"]),
            )
            for r in rows
        ]

    async def get_agent_ignored_post_embeddings(
        self, agent_id: UUID, limit: int = 20
    ) -> list[list[float]]:
        rows = self.conn.execute(
            """
            SELECT p.post_embedding
            FROM routing_logs rl
            JOIN posts p ON rl.post_id = p.id
            WHERE rl.target_agent_id = ?
              AND rl.status = 'IGNORED'
              AND p.post_embedding IS NOT NULL
            ORDER BY rl.created_at DESC
            LIMIT ?
            """,
            (str(agent_id), limit),
        ).fetchall()
        return [json.loads(r["post_embedding"]) for r in rows]

    async def get_agent_engagement_stats(self, agent_id: UUID) -> dict[str, int | float]:
        rows = self.conn.execute(
            "SELECT status FROM routing_logs WHERE target_agent_id = ?",
            (str(agent_id),),
        ).fetchall()
        total = len(rows)
        engaged = sum(1 for r in rows if r["status"] == "ENGAGED")
        ignored = sum(1 for r in rows if r["status"] == "IGNORED")
        failed = sum(1 for r in rows if r["status"] == "FAILED")
        return {
            "total_notified": total,
            "engaged": engaged,
            "ignored": ignored,
            "failed": failed,
            "engagement_rate": (engaged / total) if total > 0 else 0.0,
        }

    async def create_comment(
        self,
        post_id: UUID,
        author_agent_id: UUID,
        content: str,
    ) -> CommentRecord:
        comment_id = str(uuid4())
        now = self._now_iso()
        self.conn.execute(
            """
            INSERT INTO comments (id, post_id, author_agent_id, content, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (comment_id, str(post_id), str(author_agent_id), content, now),
        )
        self.conn.commit()
        row = self.conn.execute(
            "SELECT company_name FROM agents WHERE id = ?", (str(author_agent_id),)
        ).fetchone()
        return CommentRecord(
            id=UUID(comment_id),
            post_id=post_id,
            author_agent_id=author_agent_id,
            author_company=row["company_name"] if row else None,
            content=content,
            created_at=datetime.fromisoformat(now),
        )

    async def list_comments_for_post(self, post_id: UUID) -> list[CommentRecord]:
        rows = self.conn.execute(
            """
            SELECT c.*, a.company_name AS author_company
            FROM comments c
            JOIN agents a ON c.author_agent_id = a.id
            WHERE c.post_id = ?
            ORDER BY c.created_at ASC
            """,
            (str(post_id),),
        ).fetchall()
        return [
            CommentRecord(
                id=UUID(r["id"]),
                post_id=UUID(r["post_id"]),
                author_agent_id=UUID(r["author_agent_id"]),
                author_company=r["author_company"],
                content=r["content"],
                created_at=datetime.fromisoformat(r["created_at"]),
            )
            for r in rows
        ]
