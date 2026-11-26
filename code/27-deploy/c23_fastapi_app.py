# A production-shaped model service: typed I/O, load once, health, version, metrics, logs
import logging, time, uuid
from contextlib import asynccontextmanager
import numpy as np
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

log = logging.getLogger("triage")
MODEL_VERSION = "triage-lgbm-2026-11-01"
STATE, METRICS = {}, {"requests": 0, "errors": 0, "latency_ms": []}

class Claim(BaseModel):
    amount: float = Field(gt=0)
    days_to_report: float = Field(ge=0)
    prior_claims: int = Field(ge=0)

class Score(BaseModel):
    risk: float
    model_version: str
    request_id: str

@asynccontextmanager
async def lifespan(app):
    # Load ONCE at startup, never per request (joblib.load / lgb.Booster(model_file=...))
    STATE["model"] = lambda X: 1 / (1 + np.exp(-(-5 + 0.0004 * X[:, 1] ** 2 + 0.5 * X[:, 2])))
    yield
    STATE.clear()

app = FastAPI(title="Claims triage", lifespan=lifespan)

@app.middleware("http")
async def timing(request: Request, call_next):
    t = time.perf_counter()
    response = await call_next(request)
    METRICS["requests"] += 1
    METRICS["errors"] += response.status_code >= 500
    METRICS["latency_ms"].append((time.perf_counter() - t) * 1000)
    return response

@app.get("/health")
def health():                                    # liveness/readiness probe for Docker/K8s
    return {"status": "ok" if "model" in STATE else "loading", "model_version": MODEL_VERSION}

@app.post("/predict", response_model=Score)
def predict(claim: Claim):                       # sync def: FastAPI runs it in a thread pool
    X = np.array([[claim.amount, claim.days_to_report, claim.prior_claims]])
    risk = float(STATE["model"](X)[0])
    rid = str(uuid.uuid4())
    log.info({"request_id": rid, "features": claim.model_dump(), "risk": risk,
              "model_version": MODEL_VERSION})   # inputs + outputs logged -> drift monitoring
    return Score(risk=round(risk, 4), model_version=MODEL_VERSION, request_id=rid)

@app.get("/metrics")
def metrics():                                   # in production: prometheus_client
    lat = np.array(METRICS["latency_ms"] or [0])
    return {"requests": METRICS["requests"], "errors": METRICS["errors"],
            "p50_ms": float(np.percentile(lat, 50)), "p99_ms": float(np.percentile(lat, 99))}

if __name__ == "__main__":                       # run: uvicorn c23_fastapi_app:app --port 8000
    from fastapi.testclient import TestClient
    with TestClient(app) as client:
        print(client.get("/health").json())
        print(client.post("/predict", json={"amount": 12000, "days_to_report": 90, "prior_claims": 2}).json()["risk"])
        print("bad input ->", client.post("/predict", json={"amount": -5, "days_to_report": 1, "prior_claims": 0}).status_code)
        print({k: v for k, v in client.get("/metrics").json().items() if k in ("requests", "errors")})
