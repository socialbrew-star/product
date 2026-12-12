"""HomePulse AI — Customer-Side Home Care Memory & Unbiased Triage Engine.

Design principles & hard business constraints:
- Operates strictly from customer-volunteered context (no UC account access, no scraping).
- Never places bookings, messages professionals, or recommends unnecessary services.
- Deterministic safety & recent-service cooldown guardrails override any LLM output.
- Supports optional OpenAI LLM mode (OPENAI_API_KEY) + full offline deterministic grounded mode.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from typing import Any
import requests

CITY_CONTEXT = {
    "bengaluru": "High hard-water TDS in borewell/tanker areas (faster tap aerator, geyser scale, and bathroom glass residue) + pre-monsoon drain checks.",
    "bangalore": "High hard-water TDS in borewell/tanker areas (faster tap aerator, geyser scale, and bathroom glass residue) + pre-monsoon drain checks.",
    "delhi ncr": "Heavy seasonal dust + extreme peak-summer AC load (45°C+) + winter geyser demand.",
    "delhi": "Heavy seasonal dust + extreme peak-summer AC load (45°C+) + winter geyser demand.",
    "gurugram": "Heavy construction dust + borewell hard water + high summer AC utilization.",
    "noida": "Heavy construction dust + borewell hard water + high summer AC utilization.",
    "mumbai": "High coastal humidity & heavy monsoon (fungal/musty AC coils, balcony drain chokes, dampness).",
    "pune": "Moderate hard water + monsoon moisture & construction dust in newer suburbs.",
    "hyderabad": "Hard water scaling on bathroom/kitchen fixtures + high summer AC load.",
    "chennai": "Coastal humidity & salt air corrosion risk on outdoor AC condenser fins + year-round AC usage.",
    "kolkata": "High humidity & monsoon drainage/AC mold sensitivity.",
}

SAFETY_EMERGENCY_PATTERNS = [
    (r"\b(spark|sparks|sparking|burning smell|burnt smell|smoke|short circuit|electric shock|shock from|melting wire|mcb tripping repeatedly)\b",
     "Electrical fire/shock hazard detected"),
    (r"\b(lpg|gas cylinder|cooking gas smell|png leak|gas stove leak)\b",
     "Combustible domestic gas leak hazard detected"),
    (r"\b(burst pipe|flooding|water pouring from ceiling|main line burst|sewage overflow)\b",
     "Active major water/plumbing emergency detected"),
]


def get_city_note(city: str) -> str:
    cl = (city or "").strip().lower()
    for k, note in CITY_CONTEXT.items():
        if k in cl:
            return note
    return "Standard urban Indian dust, monsoon, and fixture wear assumptions applied (specify your city for water/humidity context)."


def parse_service_log(
    note: str,
    category: str = "Auto-detect",
    city: str = "",
    housing_type: str = "Unspecified",
    days_ago: int = 0,
) -> dict[str, Any]:
    """Convert messy post-service text or verbal technician tips into a structured Home Care Record."""
    clean_note = re.sub(r"\s+", " ", (note or "")).strip()
    if len(clean_note) < 8:
        return {
            "status": "needs_input",
            "message": "Please share a few words about what was serviced (e.g., 'bedroom AC foam jet done, guy said drain pipe is bent').",
        }

    nl = clean_note.lower()
    inferred_cat = category
    if not category or category == "Auto-detect":
        if any(k in nl for k in ["ac", "air conditioner", "split", "window", "foam", "cooling", "filter"]):
            inferred_cat = "AC Servicing & Repair"
        elif any(k in nl for k in ["bathroom", "kitchen", "sofa", "chimney", "clean", "stain", "pest"]):
            inferred_cat = "Deep Cleaning & Pest Control"
        elif any(k in nl for k in ["tap", "pipe", "aerator", "flush", "sink", "drain", "plumb"]):
            inferred_cat = "Plumbing"
        elif any(k in nl for k in ["switch", "socket", "fan", "mcb", "wiring", "light", "electric"]):
            inferred_cat = "Electrical"
        elif any(k in nl for k in ["geyser", "ro", "purifier", "washing machine", "fridge", "appliance"]):
            inferred_cat = "Appliance Care (Geyser/RO/Washer)"
        elif any(k in nl for k in ["salon", "facial", "hair", "wax", "groom"]):
            inferred_cat = "Salon & Grooming"
        else:
            inferred_cat = "General Home Upkeep"

    # Extract watch-outs from technician remarks
    watch_items = []
    if any(k in nl for k in ["drain", "bent", "drip", "pipe"]):
        watch_items.append("Watch indoor AC drain line / balcony slope during humid weeks for slow drips.")
    if any(k in nl for k in ["hard water", "scale", "white", "stain", "salt"]):
        watch_items.append("Hard-water mineral buildup flagged — avoid harsh acids on chrome fittings; wipe dry weekly.")
    if any(k in nl for k in ["gas", "pressure", "leak"]):
        watch_items.append("Technician mentioned refrigerant/leak — track cooling drop over next 2 weeks before paying for refill.")
    if any(k in nl for k in ["part", "replaced", "valve", "capacitor", "seal", "tap"]):
        watch_items.append("Component/part work noted — retain booking date for 30-to-90-day workmanship/part warranty window.")
    if not watch_items:
        watch_items.append("No acute component risk flagged in your note; preserve service date as baseline.")

    # Category-grounded DIY aftercare & realistic non-pushy trigger
    category_playbooks = {
        "AC Servicing & Repair": {
            "diy_aftercare": [
                "Rinse indoor mesh dust filters every 3–4 weeks during peak summer (2-minute DIY, zero technician needed).",
                "Keep outdoor condenser unit clear of laundry/cardboard blocking airflow.",
            ],
            "warranty_window_days": 30,
            "natural_cycle_note": "Typically 5–6 months (or pre-summer + post-monsoon). Do NOT rebook full service within 90 days unless cooling drops sharply or drain leaks.",
            "next_check_trigger": "Only act if airflow drops despite clean mesh filter, water drips indoors, or musty odor appears.",
        },
        "Deep Cleaning & Pest Control": {
            "diy_aftercare": [
                "Ventilate bathrooms/kitchen for 30–60 mins post-clean; use squeegee on shower glass to slow hard-water spots.",
                "For kitchen chimney, soak metal baffle filters in hot soapy water every 3–4 weeks.",
            ],
            "warranty_window_days": 14,
            "natural_cycle_note": "Typically 4–6 months for full deep cleaning; no repeat needed within 90 days unless moving out/festive hosting.",
            "next_check_trigger": "Adjacent seasonal needs often surface first (e.g., balcony drain clearing pre-monsoon or chimney/sofa spot care).",
        },
        "Plumbing": {
            "diy_aftercare": [
                "Unscrew and soak clogged tap aerators in white vinegar for 30 mins if pressure drops.",
                "Pour hot water + baking soda monthly down bathroom/kitchen traps to slow soap-grease buildup.",
            ],
            "warranty_window_days": 30,
            "natural_cycle_note": "Event-driven; healthy fixtures need no scheduled visits.",
            "next_check_trigger": "Only act if slow drip persists after tightening, water stains spread under sink, or geyser pressure valve weeps.",
        },
        "Electrical": {
            "diy_aftercare": [
                "Check heavy-load sockets (AC/geyser/microwave) monthly for warmth or loose plug fit.",
                "Never overload extension cords with heating appliances.",
            ],
            "warranty_window_days": 30,
            "natural_cycle_note": "Event-driven; no periodic booking needed if connections run cool and steady.",
            "next_check_trigger": "Act promptly if a switch warms up, crackles, flickers, or trips MCB.",
        },
        "Appliance Care (Geyser/RO/Washer)": {
            "diy_aftercare": [
                "Run an empty hot-tub drum clean cycle on washing machines once every 4–6 weeks.",
                "Check RO waste/reject flow and TDS reading only with a calibrated meter if taste changes.",
            ],
            "warranty_window_days": 30,
            "natural_cycle_note": "Annual geyser descaling in hard-water cities; filter changes based on litres/TDS rather than fixed 90-day dates.",
            "next_check_trigger": "Act if geyser takes >2x normal time to heat, washer vibrates abnormally, or RO leaks.",
        },
        "Salon & Grooming": {
            "diy_aftercare": [
                "Wait 24 hours before harsh sun/exfoliation after facials or waxing.",
            ],
            "warranty_window_days": 7,
            "natural_cycle_note": "Natural personal cycle (3–5 weeks).",
            "next_check_trigger": "Self-paced personal preference.",
        },
    }
    pb = category_playbooks.get(inferred_cat, {
        "diy_aftercare": ["Note which area/appliance was serviced and keep the completion date for warranty reference."],
        "warranty_window_days": 30,
        "natural_cycle_note": "Only rebook when a concrete symptom or seasonal shift warrants it.",
        "next_check_trigger": "Watch for recurring symptoms within the 30-day service window.",
    })

    remaining_warranty = max(0, pb["warranty_window_days"] - max(0, int(days_ago)))
    city_note = get_city_note(city)
    household_summary = (
        f"Home Care Log ({inferred_cat}): Serviced {days_ago}d ago"
        + (f" [{city}]" if city else "")
        + f". Note: {clean_note}. "
        + f"Warranty watch: ~{remaining_warranty}d left (typical {pb['warranty_window_days']}d). "
        + f"DIY upkeep: {pb['diy_aftercare'][0]} "
        + f"Re-check only if: {pb['next_check_trigger']}"
    )

    return {
        "status": "ok",
        "engine_mode": "deterministic_grounded",
        "record": {
            "id": f"log_{int(datetime.now(timezone.utc).timestamp())}",
            "logged_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "category": inferred_cat,
            "city": city or "Unspecified",
            "housing_type": housing_type or "Unspecified",
            "days_ago": max(0, int(days_ago)),
            "summary": clean_note,
            "watch_items": watch_items,
            "diy_aftercare": pb["diy_aftercare"],
            "typical_warranty_days": pb["warranty_window_days"],
            "remaining_warranty_days_est": remaining_warranty,
            "natural_cycle_note": pb["natural_cycle_note"],
            "next_check_trigger": pb["next_check_trigger"],
            "city_context": city_note,
            "household_share_card": household_summary,
        },
    }


def _try_llm_triage(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Optional OpenAI LLM refinement when OPENAI_API_KEY is configured."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    system_prompt = (
        "You are HomePulse AI, an unbiased customer-side Indian home care advisor. "
        "NEVER push unnecessary bookings, NEVER invent warranties, NEVER offer discounts, "
        "and ALWAYS prioritize DIY checks or 'no action needed' when safe. "
        "Respond strictly in JSON matching keys: verdict (one of DIY_SELF_CHECK_FIRST, MONITOR_NO_BOOKING_NEEDED, PROFESSIONAL_SERVICE_WARRANTED), "
        "headline, confidence (0..1), reasoning_steps (list of strings), diy_steps (list of strings), "
        "recommended_scope (string or null), avoid_unnecessary_upsells (list of strings), clarifying_questions (list of strings), assumptions (list of strings)."
    )
    try:
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                "temperature": 0.15,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
            },
            timeout=20,
        )
        if resp.status_code == 200:
            parsed = json.loads(resp.json()["choices"][0]["message"]["content"])
            if parsed.get("verdict") in {
                "DIY_SELF_CHECK_FIRST",
                "MONITOR_NO_BOOKING_NEEDED",
                "PROFESSIONAL_SERVICE_WARRANTED",
            }:
                parsed["engine_mode"] = "openai_llm_with_guardrails"
                return parsed
    except Exception:
        return None
    return None


def triage_symptom(
    symptom_text: str,
    city: str = "",
    housing_type: str = "Renter",
    home_logs: list[dict] | None = None,
    clarifications: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Unbiased symptom-to-action triage with safety & cooldown guardrails."""
    text = re.sub(r"\s+", " ", (symptom_text or "")).strip()
    if len(text) < 8:
        return {
            "verdict": "NEEDS_MORE_INFO",
            "headline": "Tell me what you're noticing in your home",
            "confidence": 0.0,
            "needs_clarification": True,
            "clarifying_questions": [
                "Which room, fixture, or appliance is showing an issue (e.g., bedroom AC, kitchen sink, bathroom tap, switchboard)?",
                "What exact symptom do you see, hear, or smell, and since when?",
            ],
            "assumptions": [],
            "reasoning_steps": ["Input too brief to diagnose responsibly."],
            "diy_steps": [],
            "recommended_scope": None,
            "avoid_unnecessary_upsells": [],
            "city_context": get_city_note(city),
            "engine_mode": "deterministic_grounded",
        }

    tl = text.lower()
    clar = clarifications or {}
    logs = home_logs or []

    # 1. HARD SAFETY GUARDRAIL (Deterministic override — never delegated to LLM)
    for pat, reason in SAFETY_EMERGENCY_PATTERNS:
        if re.search(pat, tl):
            return {
                "verdict": "EMERGENCY_SAFETY_ESCALATION",
                "headline": f"Stop & Prioritize Safety: {reason}",
                "confidence": 0.98,
                "needs_clarification": False,
                "clarifying_questions": [],
                "assumptions": ["Safety-critical keywords detected; normal app slot booking is NOT appropriate."],
                "reasoning_steps": [
                    f"Deterministic safety trigger fired: {reason}.",
                    "Scheduled marketplace slots can take hours; isolate the hazard immediately.",
                ],
                "diy_steps": [
                    "Electrical hazard: Switch off the specific MCB/main breaker immediately; do NOT touch wet switchboards.",
                    "Gas smell: Open windows/doors, turn off cylinder/PNG valve, do NOT flip electrical switches or lighters.",
                    "Major leak/burst: Shut off the flat's main angle/isolation valve and alert building security/society maintenance.",
                ],
                "recommended_scope": "Immediate Society Maintenance / Emergency Local Technician or Fire/Gas Helpline (Do NOT wait for a standard scheduled slot).",
                "avoid_unnecessary_upsells": ["Focus solely on isolating the leak/fault safely first."],
                "city_context": get_city_note(city),
                "engine_mode": "deterministic_safety_guardrail",
            }

    # Helper: check recent home log in matching category
    def recent_log_days(cat_substr: str) -> int | None:
        days = [int(l.get("days_ago", 999)) for l in logs if cat_substr in (l.get("category") or "").lower()]
        return min(days) if days else None

    # 2. AC TRIAGE
    if any(k in tl for k in ["ac", "air conditioner", "cooling", "split", "indoor unit", "compressor"]):
        recent_ac = recent_log_days("ac")
        # Ambiguous "ac not cooling" without key observations -> ask clarifying questions first!
        has_airflow_detail = any(k in tl for k in ["airflow", "air flow", "filter", "water", "drip", "leak", "warm air", "ice", "noise", "smell", "fan"]) or bool(clar)
        if not has_airflow_detail:
            return {
                "verdict": "NEEDS_CLARIFICATION",
                "headline": "2 quick checks before deciding if you need an AC technician",
                "confidence": 0.45,
                "needs_clarification": True,
                "clarifying_questions": [
                    "Is the indoor unit blowing weak air (dusty filter/coil) or strong room-temperature air (outdoor fan/gas)?",
                    "Do you notice water dripping indoors, ice on copper pipes, or a musty smell?",
                    "Roughly when was this AC last serviced (within 60 days / 3–6 months / 6+ months)?",
                ],
                "assumptions": ["Symptom lacks airflow vs temperature vs leak detail; guessing risks misbooking 'Service' vs 'Repair'."],
                "reasoning_steps": [
                    "Customers often book 'AC Service' when an outdoor/capacitor fault needs 'AC Repair', causing split-visit charges.",
                    "Checking airflow and indoor-filter dust takes 2 minutes and avoids unnecessary visits.",
                ],
                "diy_steps": ["Check that mode is set to 'Cool' (snowflake icon, ~24°C) and NOT 'Fan'/'Dry' mode."],
                "recommended_scope": None,
                "avoid_unnecessary_upsells": ["Do NOT agree to a 'gas refill' over the phone without a cooling & pressure diagnosis."],
                "city_context": get_city_note(city),
                "engine_mode": "deterministic_grounded",
            }

        # Check water dripping indoors
        if any(k in tl for k in ["water", "drip", "leaking water"]) or clar.get("drip") == "yes":
            if recent_ac is not None and recent_ac <= 30:
                return {
                    "verdict": "PROFESSIONAL_SERVICE_WARRANTED",
                    "headline": f"Likely Blocked Drain Pipe or Tilt Issue (Within ~{recent_ac}d Service Warranty Window)",
                    "confidence": 0.87,
                    "needs_clarification": False,
                    "clarifying_questions": [],
                    "assumptions": [f"Home Log shows AC serviced {recent_ac} days ago."],
                    "reasoning_steps": [
                        f"Because AC was serviced only {recent_ac} days ago, sudden indoor water dripping is commonly a shifted drain pipe or algae plug—NOT low gas.",
                        "If booked through Urban Company within 30 days, check if this qualifies as a warranty revisit rather than paying for a brand-new full service.",
                    ],
                    "diy_steps": [
                        "Place a bucket under the outdoor/balcony drain pipe end and check if condensate water is flowing freely or kinked upward.",
                    ],
                    "recommended_scope": "Warranty Re-visit (if ≤30d) or Targeted Drain-Line Flush / AC Repair Inspection — NOT a full new gas top-up.",
                    "avoid_unnecessary_upsells": [
                        "Indoor water dripping is almost never caused by low refrigerant gas (except when coils ice over first and then melt).",
                        "Verify drain pipe slope before paying for parts.",
                    ],
                    "city_context": get_city_note(city),
                    "engine_mode": "deterministic_grounded",
                }
            return {
                "verdict": "PROFESSIONAL_SERVICE_WARRANTED",
                "headline": "Targeted AC Drain-Line & Foam-Jet Cleaning (Not Gas Refill)",
                "confidence": 0.84,
                "needs_clarification": False,
                "clarifying_questions": [],
                "assumptions": ["No AC service logged in the past 30 days."],
                "reasoning_steps": [
                    "Indoor AC water dripping in humid/dusty Indian conditions is caused in most cases by a bio-slime clog in the drain tray/pipe.",
                    "Mapping directly to Foam-Jet Cleaning + Drain Flush avoids booking a pricier Repair/Gas slot unnecessarily.",
                ],
                "diy_steps": [
                    "Check balcony drain outlet for kinked/submerged pipe end (if pipe sits inside a full water bucket, it back-pressures).",
                    "Pull out and rinse indoor mesh filters under tap water and dry in shade.",
                ],
                "recommended_scope": "AC Foam-Jet Service (includes indoor drain-line pressure flush). Only escalate to Repair if evaporator coils visibly freeze into ice.",
                "avoid_unnecessary_upsells": [
                    "Beware if a technician immediately blames 'gas leak' for simple water dripping without checking drain pipe flow.",
                ],
                "city_context": get_city_note(city),
                "engine_mode": "deterministic_grounded",
            }

        # Recent-service cooldown guardrail for weak airflow / minor cooling complaint
        if recent_ac is not None and recent_ac <= 60 and ("weak" in tl or "airflow" in tl or "dust" in tl or clar.get("airflow") == "weak"):
            return {
                "verdict": "DIY_SELF_CHECK_FIRST",
                "headline": f"Cooldown Active (Serviced {recent_ac}d ago): Do a 2-Min Mesh Filter Wash First",
                "confidence": 0.90,
                "needs_clarification": False,
                "clarifying_questions": [],
                "assumptions": [f"Home Log records an AC service {recent_ac} days ago."],
                "reasoning_steps": [
                    f"Coils do not foul inside {recent_ac} days after proper jet cleaning unless heavy construction dust is right outside.",
                    "Recommending another paid servicing within 60 days would be unnecessary consumption.",
                ],
                "diy_steps": [
                    "Turn off AC & wall switch. Lift the front plastic flap, slide out the two mesh filters, rinse with plain water, dry 15 mins, and reinsert.",
                    "Check if outdoor unit fan spins freely when set to 20°C Cool.",
                ],
                "recommended_scope": None,
                "avoid_unnecessary_upsells": ["Do NOT book another AC Foam-Jet package inside 60 days unless filter wash fails and outdoor unit isn't cooling."],
                "city_context": get_city_note(city),
                "engine_mode": "deterministic_cooldown_guardrail",
            }

        # Strong warm air / outdoor unit issue -> Repair, NOT Cleaning
        if any(k in tl for k in ["warm air", "not cooling at all", "outdoor", "compressor", "trip"]) or clar.get("airflow") == "strong_warm":
            return {
                "verdict": "PROFESSIONAL_SERVICE_WARRANTED",
                "headline": "Book 'AC Repair / Inspection' — NOT Routine Foam-Jet Cleaning",
                "confidence": 0.86,
                "needs_clarification": False,
                "clarifying_questions": [],
                "assumptions": ["Strong airflow at room temperature points to capacitor, fan motor, sensor, or refrigerant fault rather than dust."],
                "reasoning_steps": [
                    "Booking routine 'AC Servicing' here often triggers the service-vs-repair team split customers complain about.",
                    "Checking outdoor fan spin and voltage stabilizer first can rule out simple power issues.",
                ],
                "diy_steps": [
                    "Verify stabilizer display is normal and outdoor unit breaker hasn't tripped.",
                    "Listen outside: if indoor fan runs 5 mins but outdoor fan/compressor never kicks in, capacitor failure is common (~₹500–₹1,000 part, NOT full compressor!).",
                ],
                "recommended_scope": "AC Not Cooling / Repair Inspection (explicitly ask technician to check capacitor & outdoor fan before touching refrigerant gas).",
                "avoid_unnecessary_upsells": [
                    "If gas IS genuinely low, demand nitrogen/soap leak detection & repair BEFORE refilling—refrigerant does not 'get used up'.",
                    "Never approve a full compressor replacement without a second opinion or authorized brand quote.",
                ],
                "city_context": get_city_note(city),
                "engine_mode": "deterministic_grounded",
            }

        return {
            "verdict": "DIY_SELF_CHECK_FIRST",
            "headline": "Run Filter & Mode Check First; Book Foam-Jet Only If Coils Are Visibly Caked",
            "confidence": 0.78,
            "needs_clarification": False,
            "clarifying_questions": [],
            "assumptions": ["General mild cooling dip reported."],
            "reasoning_steps": ["Separating quick DIY filter care from true coil fouling prevents unnecessary bookings."],
            "diy_steps": [
                "Wash indoor mesh filters and confirm Cool mode at 24°C.",
                "Peek behind the mesh at the metal fins: if visibly grey/caked with lint or last serviced >5 months ago, schedule Foam-Jet Service.",
            ],
            "recommended_scope": "AC Foam-Jet Service (only if DIY filter wash doesn't restore cooling within 1 hour).",
            "avoid_unnecessary_upsells": ["Decline automatic 'gas top-up' pitches unless cooling remains weak after coil clean and pipe temperature stays warm."],
            "city_context": get_city_note(city),
            "engine_mode": "deterministic_grounded",
        }

    # 3. PLUMBING & HARD-WATER / BATHROOM TRIAGE
    if any(k in tl for k in ["tap", "aerator", "low water", "water pressure", "sink", "drain", "flush", "clog", "white", "scale", "crust", "geyser"]):
        if any(k in tl for k in ["tap", "aerator", "low pressure", "low flow", "white", "crust", "scale"]) and "geyser" not in tl and "flush" not in tl:
            return {
                "verdict": "DIY_SELF_CHECK_FIRST",
                "headline": "Likely Hard-Water Scale in Tap Aerator (₹20 Vinegar Fix Before Calling a Plumber)",
                "confidence": 0.88,
                "needs_clarification": False,
                "clarifying_questions": [],
                "assumptions": ["Slow/spraying tap flow with white mineral crust is classic hard-water aerator clogging."],
                "reasoning_steps": [
                    "Plumbers frequently charge ₹200–₹400 visit fee just to unscrew and rinse a clogged mesh aerator.",
                    "If only 1–2 taps are slow while others run fast, the main line is healthy.",
                ],
                "diy_steps": [
                    "Unscrew the small metal/plastic tip (aerator) at the mouth of the tap counter-clockwise.",
                    "Soak the inner mesh screen in white vinegar (or lemon juice) for 30 minutes, scrub with an old toothbrush, and reattach.",
                    "Check if flow improves; only call a plumber if water is slow even with the aerator removed (internal cartridge/valve issue).",
                ],
                "recommended_scope": "Plumbing: Tap Repair / Cartridge Replacement (only if flow remains slow with aerator unscrewed).",
                "avoid_unnecessary_upsells": ["You rarely need to replace a whole mixer tap (₹2,000+) if only the ₹250 ceramic cartridge or aerator is blocked."],
                "city_context": get_city_note(city),
                "engine_mode": "deterministic_grounded",
            }
        if "geyser" in tl:
            return {
                "verdict": "PROFESSIONAL_SERVICE_WARRANTED",
                "headline": "Geyser Scale / Thermostat Check (Verify Heating Element vs Full Replacement)",
                "confidence": 0.84,
                "needs_clarification": False,
                "clarifying_questions": [],
                "assumptions": ["Geysers combine high voltage + water; avoid opening electrical casing yourself."],
                "reasoning_steps": [
                    "In hard-water cities, mineral scale coats the heating rod, slowing heating or tripping the thermal cutout.",
                    "Never open the geyser bottom cover yourself due to 230V shock risk.",
                ],
                "diy_steps": [
                    "Check if the wall power socket LED and geyser indicator light turn on.",
                    "If indicator turns off within 1–2 minutes even with cold water, internal thermal cut-out/scale is likely.",
                ],
                "recommended_scope": "Geyser Repair & Descaling Check (ask technician to show old scaled rod/multimeter continuity before replacing both element and thermostat).",
                "avoid_unnecessary_upsells": [
                    "Ask to inspect the removed part and verify spare-part MRP on the app rate card rather than paying arbitrary cash markups.",
                ],
                "city_context": get_city_note(city),
                "engine_mode": "deterministic_grounded",
            }
        if any(k in tl for k in ["drain", "sink", "clog", "slow drain", "smell"]):
            return {
                "verdict": "DIY_SELF_CHECK_FIRST",
                "headline": "Try Hot-Water & Trap Clean First; Book Plumber Only for Deep Line Blockage",
                "confidence": 0.83,
                "needs_clarification": False,
                "clarifying_questions": [],
                "assumptions": ["Standard sink/bathroom drain slowdown without sewage backflow."],
                "reasoning_steps": ["Most early bathroom/kitchen clogs sit in the removable floor-trap cup or P-trap."],
                "diy_steps": [
                    "Lift the stainless floor-trap grate and clear trapped hair/lint.",
                    "For kitchen sinks, place a basin under the U-bend P-trap, unscrew by hand, clear grease, or flush with 2 litres of hot (not boiling PVC-melting) water + dish soap.",
                    "Avoid pouring harsh drain-acid powder repeatedly—it can corrode PVC joints and chrome plates.",
                ],
                "recommended_scope": "Plumbing: Drain Unblocking (if multiple drains back up simultaneously, alert society maintenance for common shaft line).",
                "avoid_unnecessary_upsells": ["Check whether blockage is in your flat's trap vs common society riser (society handles common shafts free!)."],
                "city_context": get_city_note(city),
                "engine_mode": "deterministic_grounded",
            }

    # 4. DEEP CLEANING / CHIMNEY / BATHROOM / RENTER MOVE-OUT
    if any(k in tl for k in ["bathroom", "glass", "tile", "kitchen", "chimney", "sofa", "move out", "moving out", "deposit", "landlord", "stain", "smell", "cockroach"]):
        recent_clean = recent_log_days("clean")
        if recent_clean is not None and recent_clean <= 45 and "move" not in tl and "cockroach" not in tl:
            return {
                "verdict": "MONITOR_NO_BOOKING_NEEDED",
                "headline": f"No Professional Deep Clean Needed (Cleaned {recent_clean}d Ago)",
                "confidence": 0.87,
                "needs_clarification": False,
                "clarifying_questions": [],
                "assumptions": [f"Home Log shows cleaning completed {recent_clean} days ago."],
                "reasoning_steps": [
                    "Hard-water haze on glass or light kitchen grease within 45 days is normal daily residue, not deep-clean failure.",
                    "Repeated acid/machine scrubbing on tiles/chrome wears out glaze prematurely.",
                ],
                "diy_steps": [
                    "Wipe shower glass with 1:1 white vinegar + water spray and squeegee dry.",
                    "Degrease chimney baffle mesh in hot water + baking soda + dish liquid for 20 minutes.",
                ],
                "recommended_scope": None,
                "avoid_unnecessary_upsells": ["Skip acid-based bathroom treatments on designer/matte black or brass fittings."],
                "city_context": get_city_note(city),
                "engine_mode": "deterministic_cooldown_guardrail",
            }
        scope = (
            "Move-Out / Intense Bathroom + Kitchen Deep Cleaning (Request non-acidic descaler for chrome/marble fittings)"
            if ("move" in tl or "deposit" in tl or "landlord" in tl)
            else "Targeted Bathroom Intense Cleaning OR Kitchen Chimney & Tile Degreasing (book only the specific room needed)"
        )
        return {
            "verdict": "PROFESSIONAL_SERVICE_WARRANTED",
            "headline": "Targeted Room Deep Clean (With Fixture-Safe Chemical Guardrails)",
            "confidence": 0.84,
            "needs_clarification": False,
            "clarifying_questions": [],
            "assumptions": [f"Housing context: {housing_type}. No recent cleaning logged in past 45 days."],
            "reasoning_steps": [
                "Renters facing landlord deposit checks or homes with >3 months of hard-water/grease buildup save hours with machine scrubbing.",
                "Specify non-acidic chemicals upfront to protect chrome taps, marble, and granite.",
            ],
            "diy_steps": [
                "Move delicate toiletries/jewellery out before crew arrives and open windows for ventilation.",
            ],
            "recommended_scope": scope,
            "avoid_unnecessary_upsells": [
                "Do NOT book 'Full Home Deep Clean' if only 1–2 bathrooms or kitchen chimney need work.",
                "Ask crew to dispose of sludge in a bin bag—NOT down bathroom floor drains.",
            ],
            "city_context": get_city_note(city),
            "engine_mode": "deterministic_grounded",
        }

    # 5. ELECTRICAL (Non-emergency)
    if any(k in tl for k in ["fan", "switch", "socket", "light", "flicker", "regulator", "doorbell"]):
        return {
            "verdict": "PROFESSIONAL_SERVICE_WARRANTED",
            "headline": "Standard Electrician Visit (Bundle Small Fixes Together to Save Visit Fees)",
            "confidence": 0.82,
            "needs_clarification": False,
            "clarifying_questions": [],
            "assumptions": ["No burning/sparking hazard reported."],
            "reasoning_steps": [
                "Slow ceiling fan is often a ₹60–₹150 capacitor swap rather than a new motor.",
                "Bundling 2–3 minor electrical/fixture tasks into one electrician visit eliminates repeated minimum-visit fees.",
            ],
            "diy_steps": [
                "Check if a flickering LED bulb stops flickering in another lamp (rules out bulb vs socket).",
                "Walk your flat for any other loose switches/sockets before booking so you pay one visit charge.",
            ],
            "recommended_scope": "Electrician: Switch/Fan/Capacitor Repair (check in-app per-item rate card; confirm parts cost before installation).",
            "avoid_unnecessary_upsells": ["Replace just the fan capacitor first (~₹150–₹250 installed) rather than the whole fan."],
            "city_context": get_city_note(city),
            "engine_mode": "deterministic_grounded",
        }

    # 6. LLM fallback for novel symptoms if configured, else honest abstention/clarification
    llm_res = _try_llm_triage({
        "symptom": text,
        "city": city,
        "housing_type": housing_type,
        "home_logs": logs[-5:],
        "clarifications": clar,
    })
    if llm_res:
        llm_res["needs_clarification"] = False
        llm_res["city_context"] = get_city_note(city)
        return llm_res

    return {
        "verdict": "NEEDS_CLARIFICATION",
        "headline": "Help me narrow this down before recommending any service",
        "confidence": 0.40,
        "needs_clarification": True,
        "clarifying_questions": [
            "Which appliance or home area is affected (AC, Bathroom/Kitchen cleaning, Plumbing, Electrical, Geyser/RO/Washer)?",
            "What changed recently (noise, leak, poor cooling, stain, or error code)?",
            "If this is inside a gated apartment, does your society maintenance team cover common shaft/external lines?",
        ],
        "assumptions": ["Honest abstention: avoiding guessing a category when symptom lacks specifics."],
        "reasoning_steps": [
            "HomePulse AI abstains rather than pushing a random service category when details are ambiguous.",
        ],
        "diy_steps": [],
        "recommended_scope": None,
        "avoid_unnecessary_upsells": [],
        "city_context": get_city_note(city),
        "engine_mode": "deterministic_grounded_abstain",
    }


def verify_upsell_claim(
    category: str,
    technician_claim: str,
    observed_symptom: str = "",
    last_service_days: int | None = None,
) -> dict[str, Any]:
    """Screen 3: Unbiased second-opinion & anti-upsell verification checklist."""
    claim_l = (technician_claim or "").lower()
    sym_l = (observed_symptom or "").lower()

    if any(k in claim_l for k in ["gas", "refrigerant", "top up", "refill"]):
        red_flags = []
        if "water" in sym_l or "drip" in sym_l:
            red_flags.append("Indoor water dripping alone is usually a clogged drain pipe, NOT low gas.")
        if "cool" in sym_l and ("fine" in sym_l or "ok" in sym_l or "routine" in sym_l):
            red_flags.append("If the AC was cooling normally during routine cleaning, gas is almost certainly NOT empty.")
        if last_service_days is not None and last_service_days <= 90:
            red_flags.append(f"Last serviced {last_service_days} days ago — refrigerant does not evaporate in sealed coils.")
        return {
            "claim_assessed": "AC Refrigerant Gas Refill / Top-Up",
            "risk_level": "HIGH RED FLAG — Verify Before Paying" if red_flags else "MODERATE — Require Proof of Leak First",
            "red_flags_detected": red_flags or ["AC gas is a closed loop; it never gets 'consumed' unless there is a physical leak."],
            "three_physical_checks": [
                "Ask to see the pressure gauge ONLY while the compressor is actually running (pressure drops artificially if checked off/wrongly).",
                "Touch the thin copper pipe near the outdoor unit after 10 mins on 18°C: frost/ice buildup or warm discharge can indicate low charge, whereas steady cold sweat = normal.",
                "Demand soap-bubble or nitrogen pressure leak test FIRST — topping up gas without fixing a leak means it leaks out again in weeks.",
            ],
            "questions_to_ask": [
                "Where exactly is the physical leak, and did you test it with soap solution/nitrogen?",
                "Is this full gas charging + leak weld billed strictly through the official app add-on rate card (not cash)?",
            ],
            "recommended_stance": "Decline 'gas top-up' during routine servicing if AC was cooling normally. If cooling genuinely failed, insist on documented leak test + app-billed repair.",
        }

    if any(k in claim_l for k in ["compressor", "pcb", "motherboard", "board"]):
        return {
            "claim_assessed": "High-Ticket Compressor / PCB Replacement",
            "risk_level": "HIGH — Seek Brand/Second Opinion Before Approving",
            "red_flags_detected": [
                "Common failure mode: diagnosing expensive PCB/compressor failure on-spot without testing cheap start capacitors or sensors.",
            ],
            "three_physical_checks": [
                "Ask whether the technician tested the outdoor run capacitor (₹400–₹900 part) with a multimeter first.",
                "Ask for the exact error code blinking on the indoor unit display or LED.",
                "Check if your AC/appliance is still under OEM brand compressor warranty (many brands cover compressors for 5–10 years!).",
            ],
            "questions_to_ask": [
                "Did you verify the capacitor and voltage supply before diagnosing the PCB/compressor?",
                "Can I keep the failed original part and get an itemized app invoice?",
            ],
            "recommended_stance": "Pause and decline on-spot major replacements. Contact OEM authorized service center if unit is <5 years old or quote exceeds ₹3,500.",
        }

    if any(k in claim_l for k in ["acid", "chemical", "stone polish"]):
        return {
            "claim_assessed": "Acid / Heavy Chemical Bathroom Treatment",
            "risk_level": "MODERATE-HIGH — Fixture Damage Risk",
            "red_flags_detected": [
                "Hydrochloric/strong acids permanently pit marble, natural stone, and black/brass/chrome plating.",
            ],
            "three_physical_checks": [
                "Check if your taps/mixers are matte black, brushed gold, or designer chrome (Jaquar/Kohler) — acid strips finish permanently.",
                "Check if floor/counter is Italian marble or kota stone (acid etches calcium carbonate stone instantly).",
                "Ask to see the chemical bottle label before application.",
            ],
            "questions_to_ask": [
                "Is this descaler pH-neutral / safe for chrome and stone?",
                "Will sludge be collected in a bucket rather than flushed down the floor drain?",
            ],
            "recommended_stance": "Refuse strong acid washes on marble or coated fixtures; use neutral descalers + rotary brush instead.",
        }

    return {
        "claim_assessed": technician_claim or f"{category} Add-On / Part Replacement",
        "risk_level": "VERIFY SCOPE & PART MRP",
        "red_flags_detected": [
            "Ensure any extra part or repair beyond your booked package is genuinely faulty and priced transparently.",
        ],
        "three_physical_checks": [
            "Ask the technician to show the worn/broken part alongside a working test (e.g., multimeter reading or visible crack/leak).",
            "Check the in-app rate card for standard spare-part pricing before approving.",
            "Confirm whether the fix carries a 30-to-90-day warranty inside the app.",
        ],
        "questions_to_ask": [
            "Why isn't this covered in the base service scope I booked?",
            "Will the updated quote be added inside the official app invoice rather than off-app cash?",
        ],
        "recommended_stance": "Never pay off-app cash for undocumented add-ons; pause if price exceeds 50% of appliance value or OEM warranty applies.",
    }
