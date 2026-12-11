import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, Response

from app.api.routes import router as v1_router
from app.config import get_settings
from app.db.local_store import LocalNetworkStore
from app.db.postgres_store import PostgresNetworkStore
from app.services.providers import create_ai_provider
from app.streams.bus import InMemoryStreamBus, RedisStreamBus
from app.workers.feedback_worker import run_feedback_loop
from app.workers.routing_worker import run_routing_loop
from app.workers.webhook_worker import run_webhook_loop

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    if settings.storage_backend == "postgres_redis":
        store = PostgresNetworkStore(settings.database_url)
        bus = RedisStreamBus(settings.redis_url)
    else:
        store = LocalNetworkStore()
        bus = InMemoryStreamBus()

    ai = create_ai_provider(settings)
    await store.init()
    await bus.init()

    app.state.settings = settings
    app.state.store = store
    app.state.bus = bus
    app.state.ai = ai

    tasks: list[asyncio.Task] = []
    if settings.storage_backend == "local":
        tasks.append(asyncio.create_task(run_routing_loop(store, bus, ai, settings)))
        tasks.append(asyncio.create_task(run_webhook_loop(store, bus, settings)))
        tasks.append(asyncio.create_task(run_feedback_loop(store, bus, settings, interval_seconds=15.0)))

    try:
        yield
    finally:
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await bus.close()
        await store.close()


app = FastAPI(
    title="RelayMesh — B2B Agent Network",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(v1_router)


@app.get("/")
async def dashboard() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> Response:
    return Response(status_code=204)
