"""
Minimal FastAPI health & diagnostics endpoint for ClaimGuard AI (Phase 9).

Run standalone alongside Streamlit if an HTTP health probe is needed:
    uvicorn api.health:app --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from config.health import check_system_health

app = FastAPI(title="ClaimGuard AI Health API", version="1.0.0")


@app.get("/health")
def health_endpoint() -> JSONResponse:
    """Return non-secret system, database, model-cache, and resource readiness."""
    status = check_system_health()
    code = 200 if status.get("overall_status") == "healthy" else 503
    return JSONResponse(content=status, status_code=code)
