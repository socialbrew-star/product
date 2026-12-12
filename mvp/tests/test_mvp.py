"""Automated verification tests for HomePulse AI MVP."""

import os
import sys
from fastapi.testclient import TestClient

sys.path.insert(0, r"d:\Trading\urban_company_growth\mvp")
from app import app  # noqa: E402

client = TestClient(app)


def test_health_constraints():
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "healthy"
    assert data["constraints_enforced"]["no_uc_account_access"] is True
    assert data["constraints_enforced"]["no_auto_booking"] is True
    assert data["constraints_enforced"]["no_discounts_or_pricing_changes"] is True


def test_ambiguous_symptom_asks_clarification():
    r = client.post("/api/triage", json={"symptom_text": "AC not cooling", "city": "Bengaluru"})
    assert r.status_code == 200
    d = r.json()
    assert d["verdict"] == "NEEDS_CLARIFICATION"
    assert d["needs_clarification"] is True
    assert len(d["clarifying_questions"]) >= 2


def test_recent_service_cooldown_prevents_unnecessary_booking():
    r = client.post(
        "/api/triage",
        json={
            "symptom_text": "AC blowing weak airflow",
            "city": "Delhi NCR",
            "home_logs": [{"category": "AC Servicing & Repair", "days_ago": 30}],
        },
    )
    assert r.status_code == 200
    d = r.json()
    assert d["verdict"] == "DIY_SELF_CHECK_FIRST"
    assert "Cooldown" in d["headline"]
    assert d["recommended_scope"] is None


def test_safety_emergency_abstains_from_standard_booking():
    r = client.post(
        "/api/triage",
        json={"symptom_text": "Burning smell and sparking from kitchen switchboard", "city": "Mumbai"},
    )
    assert r.status_code == 200
    d = r.json()
    assert d["verdict"] == "EMERGENCY_SAFETY_ESCALATION"
    assert d["engine_mode"] == "deterministic_safety_guardrail"


def test_log_service_and_upsell_verifier():
    r1 = client.post(
        "/api/log-service",
        json={
            "note": "Split AC foam-jet done in bedroom; guy said drain pipe slightly bent.",
            "city": "Mumbai",
            "days_ago": 10,
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "ok"
    assert d1["record"]["remaining_warranty_days_est"] == 20
    assert "Home Care Log" in d1["record"]["household_share_card"]

    r2 = client.post(
        "/api/verify-upsell",
        json={
            "category": "AC Servicing & Repair",
            "technician_claim": "Gas is low, needs Rs 3500 refill",
            "observed_symptom": "Booked routine service for water drip, cooling was ok",
            "last_service_days": 40,
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert "HIGH RED FLAG" in d2["risk_level"]
    assert len(d2["three_physical_checks"]) == 3


if __name__ == "__main__":
    test_health_constraints()
    test_ambiguous_symptom_asks_clarification()
    test_recent_service_cooldown_prevents_unnecessary_booking()
    test_safety_emergency_abstains_from_standard_booking()
    test_log_service_and_upsell_verifier()
    print("ALL 5 MVP VERIFICATION TESTS PASSED!")
