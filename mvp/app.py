"""FastAPI server for HomePulse AI MVP."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from engine import parse_service_log, triage_symptom, verify_upsell_claim

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
FEEDBACK_LOG_PATH = os.path.join(BASE_DIR, "feedback_log.jsonl")

app = FastAPI(
    title="HomePulse AI — Unbiased Home Care Memory & Triage Copilot",
    description="Customer-side AI-native MVP solving post-service continuity void and diagnostic upsell anxiety.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class ServiceLogRequest(BaseModel):
    note: str = Field(..., min_length=1, max_length=1500)
    category: str = "Auto-detect"
    city: str = ""
    housing_type: str = "Renter"
    days_ago: int = Field(default=0, ge=0, le=1095)


class TriageRequest(BaseModel):
    symptom_text: str = Field(..., min_length=1, max_length=1500)
    city: str = ""
    housing_type: str = "Renter"
    home_logs: list[dict[str, Any]] = Field(default_factory=list)
    clarifications: dict[str, str] = Field(default_factory=dict)


class UpsellCheckRequest(BaseModel):
    category: str = "AC Servicing & Repair"
    technician_claim: str = Field(..., min_length=2, max_length=600)
    observed_symptom: str = ""
    last_service_days: int | None = Field(default=None, ge=0, le=1095)


class FeedbackRequest(BaseModel):
    task_type: str
    helpful: bool
    felt_pushy: bool = False
    decision_confidence: int = Field(default=4, ge=1, le=5)
    comment: str = ""


@app.get("/")
def serve_home() -> FileResponse:
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    llm_enabled = bool(os.getenv("OPENAI_API_KEY", "").strip())
    return {
        "status": "healthy",
        "app": "HomePulse AI",
        "engine_mode": "openai_llm_plus_guardrails" if llm_enabled else "deterministic_grounded",
        "constraints_enforced": {
            "no_uc_account_access": True,
            "no_scraping": True,
            "no_auto_booking": True,
            "no_partner_messaging": True,
            "no_discounts_or_pricing_changes": True,
            "zero_pii_stored_server_side": True,
        },
    }


@app.post("/api/log-service")
def api_log_service(req: ServiceLogRequest) -> dict[str, Any]:
    return parse_service_log(
        note=req.note,
        category=req.category,
        city=req.city,
        housing_type=req.housing_type,
        days_ago=req.days_ago,
    )


@app.post("/api/triage")
def api_triage(req: TriageRequest) -> dict[str, Any]:
    return triage_symptom(
        symptom_text=req.symptom_text,
        city=req.city,
        housing_type=req.housing_type,
        home_logs=req.home_logs,
        clarifications=req.clarifications,
    )


@app.post("/api/verify-upsell")
def api_verify_upsell(req: UpsellCheckRequest) -> dict[str, Any]:
    return verify_upsell_claim(
        category=req.category,
        technician_claim=req.technician_claim,
        observed_symptom=req.observed_symptom,
        last_service_days=req.last_service_days,
    )


@app.post("/api/feedback")
def api_feedback(req: FeedbackRequest) -> dict[str, Any]:
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "task_type": req.task_type,
        "helpful": req.helpful,
        "felt_pushy": req.felt_pushy,
        "decision_confidence": req.decision_confidence,
        "comment": req.comment[:500],
    }
    with open(FEEDBACK_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return {"status": "recorded", "entry": entry}
