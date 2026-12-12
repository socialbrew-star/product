# HomePulse AI — MVP Documentation & Deployment Guide

## Overview
**HomePulse AI** is a customer-side, zero-PII AI-native Home Care Memory & Unbiased Symptom Triage Copilot designed to solve post-service continuity loss and diagnostic upsell anxiety for Urban Company customers—without discounts, memberships, account access, scraping, or automated booking.

## Architecture
- **Frontend (`static/index.html`)**: Single-page responsive HTML/CSS/JS app with browser-only `localStorage` Home Care Memory, 3 core workflows, and live feedback capture.
- **Backend (`app.py`, `engine.py`)**: FastAPI REST service enforcing deterministic safety overrides, recent-service cooldown guardrails (to prevent unnecessary repeat bookings), and optional `OPENAI_API_KEY` LLM synthesis with zero-key deterministic grounded fallback.

## Environment Variables
| Variable | Required? | Default | Purpose |
| :--- | :---: | :--- | :--- |
| `OPENAI_API_KEY` | Optional | *(empty)* | Enables live LLM reasoning for novel symptoms; falls back cleanly to deterministic grounded mode when unset. |
| `OPENAI_MODEL` | Optional | `gpt-4o-mini` | Model used when `OPENAI_API_KEY` is configured. |

## Local Setup & Testing
```powershell
cd d:\Trading\urban_company_growth\mvp
pip install -r requirements.txt

# Run automated verification suite
python tests/test_mvp.py

# Start local server
uvicorn app:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

## Public Cloud Deployment Steps (Render / Railway)
*(Note: No external hosting credentials are present in this local environment, so no live public URL is claimed.)*
1. Push `d:\Trading\urban_company_growth\mvp` to a GitHub repository.
2. On **Render** (New Web Service) or **Railway**:
   - **Environment**: Docker (uses included `Dockerfile`) or Python 3.12 (`pip install -r requirements.txt`).
   - **Start Command**: `uvicorn app:app --host 0.0.0.0 --port $PORT`.
   - **Optional Env Var**: `OPENAI_API_KEY`.
3. Verify `/api/health` returns `{"status": "healthy"}`.

## Known Limitations
1. Browser `localStorage` does not sync across two spouses' phones automatically (solved in MVP via 1-click *Copy Household Card* for WhatsApp sharing).
2. Deterministic grounded mode covers India's top 6 core service categories; edge-case appliances fall back to clarifying questions or optional LLM mode.
3. No live Urban Company catalog pricing API integration (customer-side constraint respected).
