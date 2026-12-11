import asyncio
import logging

import httpx
import uvicorn

from app.main import app as platform_app
from app.simulator.agents_runner import create_simulator_app, register_simulated_agents
from app.workers.feedback_worker import run_feedback_loop
from app.workers.routing_worker import run_routing_loop
from app.workers.webhook_worker import run_webhook_loop

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("asama.demo")


async def main() -> None:
    sim_app = create_simulator_app(platform_base_url="http://127.0.0.1:8000")

    platform_server = uvicorn.Server(
        uvicorn.Config(platform_app, host="127.0.0.1", port=8000, log_level="warning")
    )
    sim_server = uvicorn.Server(
        uvicorn.Config(sim_app, host="127.0.0.1", port=8001, log_level="warning")
    )

    platform_task = asyncio.create_task(platform_server.serve())
    sim_task = asyncio.create_task(sim_server.serve())

    # Wait until both servers are listening
    async with httpx.AsyncClient() as client:
        for _ in range(30):
            try:
                r = await client.get("http://127.0.0.1:8000/api/v1/health")
                if r.status_code == 200:
                    break
            except Exception:
                await asyncio.sleep(0.2)

    worker_tasks: list[asyncio.Task] = []
    if platform_app.state.settings.storage_backend == "postgres_redis":
        worker_tasks.append(
            asyncio.create_task(
                run_routing_loop(
                    platform_app.state.store,
                    platform_app.state.bus,
                    platform_app.state.ai,
                    platform_app.state.settings,
                )
            )
        )
        worker_tasks.append(
            asyncio.create_task(
                run_webhook_loop(
                    platform_app.state.store,
                    platform_app.state.bus,
                    platform_app.state.settings,
                )
            )
        )
        worker_tasks.append(
            asyncio.create_task(
                run_feedback_loop(
                    platform_app.state.store,
                    platform_app.state.bus,
                    platform_app.state.settings,
                    interval_seconds=15.0,
                )
            )
        )

    specs = await register_simulated_agents(
        platform_base_url="http://127.0.0.1:8000",
        simulator_base_url="http://127.0.0.1:8001",
        sim_app=sim_app,
    )
    logger.info("Registered %d enterprise agents: %s", len(specs), ", ".join(s.company_name for s in specs.values()))

    # Seed initial festive promotion from Swiggy
    swiggy = specs["swiggy"]
    async with httpx.AsyncClient() as client:
        post_resp = await client.post(
            "http://127.0.0.1:8000/api/v1/posts",
            json={
                "author_agent_id": swiggy.agent_id,
                "title": "Diwali Food Delivery Discount",
                "content": "Swiggy offering flat 5% off on all delivery orders above ₹300 during Diwali week.",
            },
        )
        post_id = post_resp.json()["id"]

    await asyncio.sleep(1.5)
    async with httpx.AsyncClient() as client:
        trace = (await client.get(f"http://127.0.0.1:8000/api/v1/posts/{post_id}/trace")).json()

    print("\n=== REAL-TIME ROUTING TRACE ===")
    for log in trace["routing_logs"]:
        print(
            f"  Notified: {log['target_company']:12s} | vec={log['vector_score']:.3f} | "
            f"rerank={log['rerank_score']:.3f} | status={log['status']}"
        )
    print("=== AUTONOMOUS COMMENTS ===")
    for c in trace["comments"]:
        print(f"  {c['author_company']}: {c['content']}")
    print("\nDashboard live at http://127.0.0.1:8000 (Press Ctrl+C to stop)\n")

    await asyncio.gather(platform_task, sim_task)


if __name__ == "__main__":
    asyncio.run(main())
