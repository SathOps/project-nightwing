"""HTTP API for a live site.

    GET  /healthz            process is up (no auth)
    GET  /readyz             index is readable (no auth)
    GET  /metrics            Prometheus text format
    POST /v1/ingest          a batch of telemetry and frames; returns the alerts it raised
    GET  /v1/alerts          newest first, filter by severity, category and time
    GET  /v1/entities        tracked vehicles, people, ... with their visits
    GET  /v1/frames/{id}     one frame with its detections and telemetry
    GET  /v1/search?q=       plain-English search
    GET  /v1/summary         one sentence about the last 24 hours
    POST /v1/ask             ask the analyst; pass a thread_id to ask follow-ups

Every route except the two health checks needs `Authorization: Bearer $NIGHTWING_API_KEY`
when a key is configured. The CLI refuses to listen on a public interface without one.
"""

from __future__ import annotations

import hmac
import logging
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Response
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .. import __version__
from ..models import Alert, FlightMode, Frame, Severity, Telemetry
from .live import LiveService

log = logging.getLogger(__name__)

MAX_BODY_BYTES = 8 * 1024 * 1024
MAX_CLOCK_SKEW = timedelta(hours=24)
MAX_CONCURRENT_QUESTIONS = 4      # each one can hold a model for a minute; more just queue up behind it


_BEARER = HTTPBearer(auto_error=False)      # module level: FastAPI resolves annotations against module globals


# --------------------------------------------------------------------- payloads

class _In(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)      # a typo in a field name is an error, not a default


class TelemetryIn(_In):
    ts: datetime = Field(description="ISO 8601. With a UTC offset it is converted to site time; without one it is site time.")
    drone_id: str = Field("dock-1", max_length=100)
    mission_id: str | None = Field(None, max_length=200)
    mode: FlightMode = FlightMode.HOLD
    lat: float | None = Field(None, ge=-90, le=90)
    lon: float | None = Field(None, ge=-180, le=180)
    x_m: float | None = Field(None, description="Metres east of the dock. Send this and y_m, or lat and lon.")
    y_m: float | None = None
    alt_m: float = Field(description="Metres above ground.")
    heading_deg: float = 0.0
    speed_mps: float = 0.0
    gimbal_pitch_deg: float = Field(-90.0, ge=-90, le=90)
    battery_pct: float = Field(ge=0, le=100)
    gps_sats: int = Field(14, ge=0)
    wind_mps: float = Field(0.0, ge=0)
    link_quality: float = Field(1.0, ge=0, le=1)

    @model_validator(mode="after")
    def _has_position(self) -> TelemetryIn:
        if (self.x_m is None or self.y_m is None) and (self.lat is None or self.lon is None):
            raise ValueError("send a position: lat and lon, or x_m and y_m")
        return self


class FrameIn(_In):
    ts: datetime = Field(description="ISO 8601, same rules as telemetry.")
    description: str = Field(min_length=1, max_length=4000, description="Caption of the frame, usually from a VLM.")
    frame_id: int | None = Field(None, ge=1, le=2**62, description="Send your own to make retries safe; else one is assigned.")
    mission_id: str | None = Field(None, max_length=200)
    objects: list[dict[str, Any]] | None = Field(None, max_length=100, description="Structured objects, if the VLM returned any.")
    source: str = Field("api", max_length=100)


class IngestIn(_In):
    telemetry: list[TelemetryIn] = Field(default_factory=list, max_length=5000)
    frames: list[FrameIn] = Field(default_factory=list, max_length=1000)


class IngestOut(BaseModel):
    telemetry: int
    frames: int
    duplicates: int
    alerts: list[Alert]


class AskIn(_In):
    question: str = Field(min_length=1, max_length=2000)
    thread_id: str = Field("default", min_length=1, max_length=100)


class AskOut(BaseModel):
    text: str
    mode: str = Field(description="Which model answered, or 'offline'.")
    tool_calls: list[str]
    elapsed_s: float
    unverified_refs: list[str] = Field(description="Times and frame numbers in the answer that no evidence supports.")


# ---------------------------------------------------------------- body size limit

class _BodyLimit:
    """Reject oversized bodies while they stream in, whether or not Content-Length was honest."""

    def __init__(self, app, limit: int):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        declared = next((v for k, v in scope["headers"] if k == b"content-length"), b"0")
        if declared.isdigit() and int(declared) > self.limit:
            return await self._reject(scope, receive, send)
        seen = 0

        async def limited():
            nonlocal seen
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > self.limit:
                raise HTTPException(413, f"body is larger than {self.limit} bytes")
            return message

        return await self.app(scope, limited, send)

    async def _reject(self, scope, receive, send):
        await JSONResponse({"detail": f"body is larger than {self.limit} bytes"}, status_code=413)(scope, receive, send)


# --------------------------------------------------------------------------- app

def create_app(service: LiveService, api_key: str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        service.close()

    app = FastAPI(title="Nightwing", version=__version__, lifespan=lifespan,
                  description="Drone security analyst: live ingest, alerts, search and questions for one site.")
    app.add_middleware(_BodyLimit, limit=MAX_BODY_BYTES)
    questions = threading.BoundedSemaphore(MAX_CONCURRENT_QUESTIONS)

    def authorised(cred: Annotated[HTTPAuthorizationCredentials | None, Depends(_BEARER)]) -> None:
        if api_key and not (cred and hmac.compare_digest(cred.credentials.encode(), api_key.encode())):
            raise HTTPException(401, "missing or wrong API key", headers={"WWW-Authenticate": "Bearer"})

    auth = [Depends(authorised)]
    local = service.prop.to_local_time

    def footage_time(ts: datetime) -> datetime:
        """Site-local time, refusing dates in the future: retention counts back from the newest item,
        so a single frame stamped 2099 would otherwise delete everything."""
        t = local(ts)
        if t > local(datetime.now(timezone.utc)) + MAX_CLOCK_SKEW:
            raise HTTPException(422, f"timestamp {ts.isoformat()} is more than a day in the future; check the sender's clock")
        return t

    # ------------------------------------------------------------- operations
    @app.get("/healthz", tags=["operations"])
    def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz", tags=["operations"])
    def readyz() -> dict[str, str]:
        if not service.healthy():
            raise HTTPException(503, "index is not readable")
        return {"status": "ready", "site": service.prop.name, "analyst": service.analyst.mode}

    @app.get("/metrics", tags=["operations"], dependencies=auth, response_class=Response)
    def metrics() -> Response:
        lines = []
        for name, (kind, text, value) in service.metrics().items():
            lines += [f"# HELP nightwing_{name} {text}", f"# TYPE nightwing_{name} {kind}", f"nightwing_{name} {round(value, 3)}"]
        return Response("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

    # ----------------------------------------------------------------- ingest
    @app.post("/v1/ingest", tags=["ingest"], dependencies=auth)
    def ingest(batch: IngestIn) -> IngestOut:
        telemetry = []
        for t in batch.telemetry:
            d = t.model_dump()
            if t.x_m is None or t.y_m is None:
                d["x_m"], d["y_m"] = service.prop.to_local(t.lat, t.lon)
            elif t.lat is None or t.lon is None:
                d["lat"], d["lon"] = service.prop.to_latlon(t.x_m, t.y_m)
            telemetry.append(Telemetry(**{**d, "ts": footage_time(t.ts)}))
        frames = [(f.frame_id, Frame(frame_id=0, ts=footage_time(f.ts), mission_id=f.mission_id, description=f.description,
                                     source=f.source, vlm_objects=f.objects)) for f in batch.frames]
        return IngestOut(**vars(service.ingest(telemetry, frames)))

    # ------------------------------------------------------------------- read
    @app.get("/v1/alerts", tags=["read"], dependencies=auth)
    def alerts(min_severity: Severity = Severity.INFO, category: Literal["security", "safety"] | None = None,
               start: datetime | None = None, end: datetime | None = None,
               limit: Annotated[int, Query(ge=1, le=1000)] = 100, offset: Annotated[int, Query(ge=0)] = 0) -> list[dict[str, Any]]:
        return service.search.alerts(min_severity, local(start) if start else None, local(end) if end else None,
                                     category, limit=limit, offset=offset, newest_first=True)

    @app.get("/v1/entities", tags=["read"], dependencies=auth)
    def entities(object_class: Literal["vehicle", "person", "animal", "package", "hazard"] | None = None) -> list[dict[str, Any]]:
        return service.search.entities(object_class)

    @app.get("/v1/frames/{frame_id}", tags=["read"], dependencies=auth)
    def frame(frame_id: int) -> dict[str, Any]:
        found = service.search.frame(frame_id)
        if found is None:
            raise HTTPException(404, f"frame {frame_id} is not in the index")
        return found

    @app.get("/v1/search", tags=["read"], dependencies=auth)
    def search(q: Annotated[str, Query(min_length=1, max_length=500)]) -> dict[str, Any]:
        """The query is parsed into filters. `intent` says which kind of result came back."""
        parsed, results = service.toolkit.search.natural(q)
        return {"intent": parsed.intent, "interpreted_as": parsed.filter.describe(),
                "results": [asdict(r) if parsed.intent == "sightings" else r for r in results]}

    # ---------------------------------------------------------------- analyst
    def with_analyst(fn):
        if not questions.acquire(blocking=False):
            raise HTTPException(429, "the analyst is busy, try again shortly", headers={"Retry-After": "10"})
        try:
            return fn()
        finally:
            questions.release()

    @app.get("/v1/summary", tags=["analyst"], dependencies=auth)
    def summary() -> AskOut:
        return AskOut(**asdict(with_analyst(service.analyst.summary)))

    @app.post("/v1/ask", tags=["analyst"], dependencies=auth)
    def ask(body: AskIn) -> AskOut:
        return AskOut(**asdict(with_analyst(lambda: service.analyst.ask(body.question, f"api-{body.thread_id}"))))

    return app
