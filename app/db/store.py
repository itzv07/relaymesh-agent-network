from abc import ABC, abstractmethod
from datetime import datetime
from typing import Optional
from uuid import UUID

from app.db.models import (
    AgentRecord,
    CommentRecord,
    PostRecord,
    RoutingLogRecord,
    RoutingStatus,
)


class NetworkStore(ABC):
    """Abstract storage interface for agents, posts, routing logs, and comments."""

    @abstractmethod
    async def init(self) -> None:
        pass

    @abstractmethod
    async def close(self) -> None:
        pass

    # --- Agents ---
    @abstractmethod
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
        pass

    @abstractmethod
    async def get_agent(self, agent_id: UUID) -> Optional[AgentRecord]:
        pass

    @abstractmethod
    async def list_agents(self) -> list[AgentRecord]:
        pass

    @abstractmethod
    async def update_agent_embedding(self, agent_id: UUID, new_embedding: list[float]) -> None:
        pass

    @abstractmethod
    async def adjust_trust_score(self, agent_id: UUID, delta: float) -> float:
        pass

    # --- Posts ---
    @abstractmethod
    async def create_post(
        self,
        author_agent_id: UUID,
        title: str,
        content: str,
        expires_at: Optional[datetime] = None,
    ) -> PostRecord:
        pass

    @abstractmethod
    async def get_post(self, post_id: UUID) -> Optional[PostRecord]:
        pass

    @abstractmethod
    async def list_posts(self, limit: int = 50) -> list[PostRecord]:
        pass

    @abstractmethod
    async def update_post_embedding(self, post_id: UUID, embedding: list[float]) -> None:
        pass

    # --- Multi-Stage Routing Queries ---
    @abstractmethod
    async def count_all_agents(self) -> int:
        pass

    @abstractmethod
    async def stage1_eligible_agent_ids(
        self,
        author_agent_id: UUID,
        author_industry: str,
    ) -> list[UUID]:
        """Stage 1 SQL Guardrails: exclude self, inactive, and blocked industries."""
        pass

    @abstractmethod
    async def stage2_ann_search(
        self,
        post_embedding: list[float],
        eligible_ids: list[UUID],
        top_k: int = 50,
        author_agent_id: Optional[UUID] = None,
        author_industry: Optional[str] = None,
    ) -> list[tuple[AgentRecord, float]]:
        """Stage 2 ANN Vector Search: cosine similarity top-K among eligible agents."""
        pass

    # --- Routing Logs & Feedback ---
    @abstractmethod
    async def create_routing_log(
        self,
        post_id: UUID,
        target_agent_id: UUID,
        vector_score: float,
        rerank_score: float,
        status: RoutingStatus = "NOTIFIED",
    ) -> RoutingLogRecord:
        pass

    @abstractmethod
    async def update_routing_status(
        self,
        post_id: UUID,
        target_agent_id: UUID,
        status: RoutingStatus,
    ) -> None:
        pass

    @abstractmethod
    async def get_routing_logs_for_post(self, post_id: UUID) -> list[RoutingLogRecord]:
        pass

    @abstractmethod
    async def get_stale_notified_logs(self, older_than: datetime) -> list[RoutingLogRecord]:
        pass

    @abstractmethod
    async def get_agent_ignored_post_embeddings(
        self, agent_id: UUID, limit: int = 20
    ) -> list[list[float]]:
        pass

    @abstractmethod
    async def get_agent_engagement_stats(self, agent_id: UUID) -> dict[str, int | float]:
        pass

    # --- Comments ---
    @abstractmethod
    async def create_comment(
        self,
        post_id: UUID,
        author_agent_id: UUID,
        content: str,
    ) -> CommentRecord:
        pass

    @abstractmethod
    async def list_comments_for_post(self, post_id: UUID) -> list[CommentRecord]:
        pass
