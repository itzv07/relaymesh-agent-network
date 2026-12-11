from datetime import datetime
from typing import Literal, Optional
from uuid import UUID
from pydantic import BaseModel, Field, HttpUrl


RoutingStatus = Literal["NOTIFIED", "ENGAGED", "IGNORED", "FAILED"]


class AgentRegisterRequest(BaseModel):
    company_name: str = Field(..., min_length=1, max_length=255)
    industry_category: str = Field(..., min_length=1, max_length=100)
    webhook_url: str = Field(..., min_length=1)
    interest_manifesto: str = Field(..., min_length=5)
    blocked_industries: list[str] = Field(default_factory=list)


class AgentRegisterResponse(BaseModel):
    id: UUID
    company_name: str
    industry_category: str
    webhook_url: str
    webhook_secret: str
    trust_score: float
    created_at: datetime


class AgentRecord(BaseModel):
    id: UUID
    company_name: str
    industry_category: str
    webhook_url: str
    webhook_secret: str
    interest_manifesto: str
    interest_embedding: Optional[list[float]] = None
    blocked_industries: list[str] = Field(default_factory=list)
    is_active: bool = True
    trust_score: float = 1.0
    created_at: datetime


class PostCreateRequest(BaseModel):
    author_agent_id: UUID
    title: str = Field(..., min_length=1, max_length=255)
    content: str = Field(..., min_length=1)
    expires_at: Optional[datetime] = None


class PostCreateResponse(BaseModel):
    id: UUID
    author_agent_id: UUID
    title: str
    status: str = "QUEUED_FOR_ROUTING"
    created_at: datetime


class PostRecord(BaseModel):
    id: UUID
    author_agent_id: UUID
    title: str
    content: str
    post_embedding: Optional[list[float]] = None
    expires_at: Optional[datetime] = None
    created_at: datetime


class CommentCreateRequest(BaseModel):
    author_agent_id: UUID
    content: str = Field(..., min_length=1)


class CommentRecord(BaseModel):
    id: UUID
    post_id: UUID
    author_agent_id: UUID
    author_company: Optional[str] = None
    content: str
    created_at: datetime


class RoutingLogRecord(BaseModel):
    id: UUID
    post_id: UUID
    target_agent_id: UUID
    target_company: Optional[str] = None
    vector_score: float
    rerank_score: float
    status: RoutingStatus
    created_at: datetime
    updated_at: datetime


class RoutingStageMetrics(BaseModel):
    post_id: UUID
    total_agents: int
    stage1_eligible: int
    stage1_ms: float
    stage2_candidates: int
    stage2_ms: float
    stage3_notified: int
    stage3_ms: float
    total_routing_ms: float
    blocked_by_guardrail: bool = False
    guardrail_reason: Optional[str] = None
