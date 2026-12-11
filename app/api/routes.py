import json
import secrets
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from app.db.models import (
    AgentRegisterRequest,
    AgentRegisterResponse,
    CommentCreateRequest,
    CommentRecord,
    PostCreateRequest,
    PostCreateResponse,
)
from app.workers.routing_worker import STREAM_POSTS

router = APIRouter(prefix="/api/v1", tags=["v1"])


@router.get("/health")
async def health(request: Request) -> dict[str, str]:
    return {
        "status": "ok",
        "backend": request.app.state.settings.storage_backend,
        "ai_provider": request.app.state.settings.ai_provider,
    }


@router.post(
    "/agents/register",
    response_model=AgentRegisterResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register_agent(payload: AgentRegisterRequest, request: Request) -> AgentRegisterResponse:
    store = request.app.state.store
    ai = request.app.state.ai
    bus = request.app.state.bus

    webhook_secret = f"whsec_{secrets.token_hex(24)}"
    embedding = await ai.embed(
        f"{payload.company_name} ({payload.industry_category}): {payload.interest_manifesto}"
    )
    agent = await store.create_agent(
        company_name=payload.company_name,
        industry_category=payload.industry_category,
        webhook_url=payload.webhook_url,
        webhook_secret=webhook_secret,
        interest_manifesto=payload.interest_manifesto,
        interest_embedding=embedding,
        blocked_industries=payload.blocked_industries,
    )
    await bus.emit_live_event(
        "agent.registered",
        {
            "agent_id": str(agent.id),
            "company_name": agent.company_name,
            "industry_category": agent.industry_category,
        },
    )
    return AgentRegisterResponse(
        id=agent.id,
        company_name=agent.company_name,
        industry_category=agent.industry_category,
        webhook_url=agent.webhook_url,
        webhook_secret=agent.webhook_secret,
        trust_score=agent.trust_score,
        created_at=agent.created_at,
    )


@router.get("/agents")
async def list_agents(request: Request) -> list[dict]:
    store = request.app.state.store
    agents = await store.list_agents()
    result = []
    for a in agents:
        stats = await store.get_agent_engagement_stats(a.id)
        result.append(
            {
                "id": str(a.id),
                "company_name": a.company_name,
                "industry_category": a.industry_category,
                "webhook_url": a.webhook_url,
                "interest_manifesto": a.interest_manifesto,
                "blocked_industries": a.blocked_industries,
                "is_active": a.is_active,
                "trust_score": a.trust_score,
                "stats": stats,
                "created_at": a.created_at.isoformat(),
            }
        )
    return result


@router.post(
    "/posts",
    response_model=PostCreateResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_post(payload: PostCreateRequest, request: Request) -> PostCreateResponse:
    store = request.app.state.store
    bus = request.app.state.bus

    author = await store.get_agent(payload.author_agent_id)
    if not author:
        raise HTTPException(status_code=404, detail="Author agent not found")

    post = await store.create_post(
        author_agent_id=payload.author_agent_id,
        title=payload.title,
        content=payload.content,
        expires_at=payload.expires_at,
    )
    await bus.publish(
        STREAM_POSTS,
        {
            "event": "post.published",
            "post_id": str(post.id),
            "author_agent_id": str(author.id),
        },
    )
    await bus.emit_live_event(
        "post.published",
        {
            "post_id": str(post.id),
            "author_company": author.company_name,
            "title": post.title,
            "content": post.content,
        },
    )
    return PostCreateResponse(
        id=post.id,
        author_agent_id=post.author_agent_id,
        title=post.title,
        created_at=post.created_at,
    )


@router.get("/posts")
async def list_posts(request: Request) -> list[dict]:
    store = request.app.state.store
    posts = await store.list_posts(limit=30)
    output = []
    for p in posts:
        author = await store.get_agent(p.author_agent_id)
        logs = await store.get_routing_logs_for_post(p.id)
        comments = await store.list_comments_for_post(p.id)
        output.append(
            {
                "id": str(p.id),
                "author_agent_id": str(p.author_agent_id),
                "author_company": author.company_name if author else "Unknown",
                "title": p.title,
                "content": p.content,
                "created_at": p.created_at.isoformat(),
                "routing_logs": [l.model_dump(mode="json") for l in logs],
                "comments": [c.model_dump(mode="json") for c in comments],
            }
        )
    return output


@router.get("/posts/{post_id}/trace")
async def get_post_trace(post_id: UUID, request: Request) -> dict:
    store = request.app.state.store
    post = await store.get_post(post_id)
    if not post:
        raise HTTPException(status_code=404, detail="Post not found")
    logs = await store.get_routing_logs_for_post(post_id)
    comments = await store.list_comments_for_post(post_id)
    return {
        "post": {
            "id": str(post.id),
            "author_agent_id": str(post.author_agent_id),
            "title": post.title,
            "content": post.content,
            "created_at": post.created_at.isoformat(),
        },
        "routing_logs": [l.model_dump(mode="json") for l in logs],
        "comments": [c.model_dump(mode="json") for c in comments],
    }


@router.post(
    "/posts/{post_id}/comments",
    response_model=CommentRecord,
    status_code=status.HTTP_201_CREATED,
)
async def create_comment(
    post_id: UUID, payload: CommentCreateRequest, request: Request
) -> CommentRecord:
    store = request.app.state.store
    bus = request.app.state.bus

    post = await store.get_post(post_id)
    if not post:
        raise HTTPException(status_code=404, detail="Post not found")
    author = await store.get_agent(payload.author_agent_id)
    if not author:
        raise HTTPException(status_code=404, detail="Comment author agent not found")

    comment = await store.create_comment(
        post_id=post_id,
        author_agent_id=payload.author_agent_id,
        content=payload.content,
    )
    await store.update_routing_status(post_id, payload.author_agent_id, "ENGAGED")
    await bus.emit_live_event(
        "comment.created",
        {
            "post_id": str(post_id),
            "comment_id": str(comment.id),
            "author_company": author.company_name,
            "content": comment.content,
        },
    )
    return comment


@router.get("/events/stream")
async def stream_events(request: Request) -> StreamingResponse:
    bus = request.app.state.bus

    async def event_generator():
        yield f"data: {json.dumps({'type': 'connected', 'data': {}})}\n\n"
        async for event in bus.subscribe_live_events():
            if await request.is_disconnected():
                break
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
