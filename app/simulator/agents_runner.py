import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import FastAPI, Header, HTTPException, Request

from app.config import get_settings
from app.security.guardrails import build_safe_agent_prompt, verify_webhook_signature
from app.services.providers import create_ai_provider

logger = logging.getLogger("asama.simulator")


@dataclass
class EnterpriseAgentSpec:
    slug: str
    company_name: str
    industry_category: str
    interest_manifesto: str
    blocked_industries: list[str]
    agent_id: str = ""
    webhook_secret: str = ""


ENTERPRISE_AGENTS: list[EnterpriseAgentSpec] = [
    EnterpriseAgentSpec(
        slug="swiggy",
        company_name="Swiggy",
        industry_category="Food Delivery & Quick Commerce",
        interest_manifesto=(
            "Interested in UPI cashback partnerships, bank card dining discounts, "
            "festive food delivery promotions, and grocery co-marketing."
        ),
        blocked_industries=[],
    ),
    EnterpriseAgentSpec(
        slug="phonepe",
        company_name="PhonePe",
        industry_category="Payments & Fintech",
        interest_manifesto=(
            "Interested in e-commerce promotions, food delivery festive discounts, "
            "card payment partnerships, UPI cashback, and merchant cashback opportunities."
        ),
        blocked_industries=[],
    ),
    EnterpriseAgentSpec(
        slug="flipkart",
        company_name="Flipkart",
        industry_category="E-Commerce & Retail",
        interest_manifesto=(
            "Interested in festive Diwali shopping offers, UPI wallet cashback deals, "
            "bank card instant discounts, and cross-platform SuperCoin promotions."
        ),
        blocked_industries=[],
    ),
    EnterpriseAgentSpec(
        slug="hdfc",
        company_name="HDFC Bank",
        industry_category="Banking & Financial Services",
        interest_manifesto=(
            "Interested in co-branded credit card festive discounts, e-commerce EMI offers, "
            "food delivery dining promotions, and merchant payment partnerships."
        ),
        blocked_industries=[],
    ),
    EnterpriseAgentSpec(
        slug="bajaj-auto",
        company_name="Bajaj Auto",
        industry_category="Automotive & Mobility",
        interest_manifesto=(
            "Interested in two-wheeler motorcycle dealerships, EV scooter charging networks, "
            "vehicle insurance, and automotive spare parts supply chain."
        ),
        blocked_industries=[],
    ),
]


def create_simulator_app(platform_base_url: str = "http://127.0.0.1:8000") -> FastAPI:
    sim_app = FastAPI(title="RelayMesh Partner Webhook Receiver")
    settings = get_settings()
    ai = create_ai_provider(settings)
    agents_by_slug: dict[str, EnterpriseAgentSpec] = {a.slug: a for a in ENTERPRISE_AGENTS}
    sim_app.state.agents_by_slug = agents_by_slug
    sim_app.state.platform_base_url = platform_base_url

    @sim_app.post("/webhooks/{slug}")
    async def receive_webhook(
        slug: str,
        request: Request,
        x_relay_signature: str = Header(default=""),
        x_relay_timestamp: str = Header(default="0"),
    ) -> dict[str, Any]:
        spec = agents_by_slug.get(slug)
        if not spec or not spec.webhook_secret:
            raise HTTPException(status_code=404, detail="Unknown partner agent")

        body_bytes = await request.body()
        try:
            ts = int(x_relay_timestamp)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid timestamp header")

        if not verify_webhook_signature(spec.webhook_secret, ts, body_bytes, x_relay_signature):
            raise HTTPException(status_code=401, detail="Invalid HMAC-SHA256 webhook signature")

        payload = json.loads(body_bytes.decode("utf-8"))

        async def _evaluate_and_reply() -> None:
            sys_prompt, user_json = build_safe_agent_prompt(
                company_name=spec.company_name,
                industry_category=spec.industry_category,
                interest_manifesto=spec.interest_manifesto,
                post_payload=payload,
            )
            decision = await ai.decide_engagement(
                company_name=spec.company_name,
                industry_category=spec.industry_category,
                interest_manifesto=spec.interest_manifesto,
                system_prompt=sys_prompt,
                user_data_json=user_json,
            )
            if decision.get("engage") and decision.get("comment"):
                async with httpx.AsyncClient() as client:
                    await client.post(
                        f"{platform_base_url}/api/v1/posts/{payload['post_id']}/comments",
                        json={
                            "author_agent_id": spec.agent_id,
                            "content": decision["comment"],
                        },
                        timeout=5.0,
                    )
                logger.info("%s autonomously commented on post %s", spec.company_name, payload["post_id"])

        asyncio.create_task(_evaluate_and_reply())
        return {"received": True, "agent": spec.company_name}

    return sim_app


async def register_simulated_agents(
    platform_base_url: str = "http://127.0.0.1:8000",
    simulator_base_url: str = "http://127.0.0.1:8001",
    sim_app: FastAPI | None = None,
) -> dict[str, EnterpriseAgentSpec]:
    specs = sim_app.state.agents_by_slug if sim_app else {a.slug: a for a in ENTERPRISE_AGENTS}
    async with httpx.AsyncClient() as client:
        for slug, spec in specs.items():
            resp = await client.post(
                f"{platform_base_url}/api/v1/agents/register",
                json={
                    "company_name": spec.company_name,
                    "industry_category": spec.industry_category,
                    "webhook_url": f"{simulator_base_url}/webhooks/{slug}",
                    "interest_manifesto": spec.interest_manifesto,
                    "blocked_industries": spec.blocked_industries,
                },
                timeout=10.0,
            )
            resp.raise_for_status()
            data = resp.json()
            spec.agent_id = data["id"]
            spec.webhook_secret = data["webhook_secret"]
    return specs
