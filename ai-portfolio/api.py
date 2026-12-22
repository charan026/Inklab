"""Serve all three projects using a local REST API."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from retrieve import SearchIndex, DEMO
import telemetry
import vision

app = FastAPI(title="AI Portfolio — three ML services", version="1.0.0")
index = SearchIndex(DEMO)

class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=3, ge=1, le=10)
    threshold: float = Field(default=0.14, ge=0, le=1)

class DigitRequest(BaseModel):
    pixels: list[float] = Field(min_length=64, max_length=64)

class TelemetryRequest(BaseModel):
    cpu_pct: float = Field(ge=0, le=100)
    latency_ms: float = Field(ge=0)
    error_pct: float = Field(ge=0, le=100)
    requests_per_sec: float = Field(ge=0)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/retrieve")
def retrieve(req: SearchRequest):
    try:
        return index.search(req.query, req.k, req.threshold)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/digit")
def digit(req: DigitRequest):
    try:
        return vision.predict(req.pixels)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/anomaly")
def anomaly(req: TelemetryRequest):
    try:
        return telemetry.predict([req.cpu_pct, req.latency_ms, req.error_pct, req.requests_per_sec])
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/metrics")
def metrics():
    return {"vision": vision.train()[1], "telemetry_synthetic": telemetry.train()[2]}
