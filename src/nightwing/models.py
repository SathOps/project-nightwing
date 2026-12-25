"""Core domain types shared by every stage of the pipeline.

The pipeline is a chain of pure-ish transforms over these records:

    Telemetry + Frame  ->  Detection  ->  (Entity, Event)  ->  Alert
                                     \\->  index rows      ->  agent context

Keeping them as small pydantic models makes the stages easy to test in
isolation and lets the same objects be written to SQLite, JSONL and the UI.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class FlightMode(str, Enum):
    DOCKED = "docked"
    TAKEOFF = "takeoff"
    TRANSIT = "transit"
    HOLD = "hold"
    RTB = "rtb"
    LANDING = "landing"

    @property
    def airborne(self) -> bool:
        return self not in (FlightMode.DOCKED,)


class Severity(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return _SEVERITY_RANK[self]

    @classmethod
    def parse(cls, value: str | Severity) -> Severity:
        return value if isinstance(value, Severity) else cls(str(value).lower())


_SEVERITY_RANK = {
    Severity.INFO: 0,
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


class Telemetry(BaseModel):
    """One telemetry sample from the drone (1 Hz in the simulator)."""

    ts: datetime
    drone_id: str = "dock-1"
    mission_id: str | None = None
    mode: FlightMode = FlightMode.DOCKED
    x_m: float = 0.0
    y_m: float = 0.0
    lat: float = 0.0
    lon: float = 0.0
    alt_m: float = 0.0
    heading_deg: float = 0.0
    speed_mps: float = 0.0
    gimbal_pitch_deg: float = -90.0
    battery_pct: float = 100.0
    gps_sats: int = 14
    wind_mps: float = 2.0
    link_quality: float = 1.0


class Frame(BaseModel):
    """A single video frame as seen by the analyst.

    For simulated footage `description` is the scene text produced by the
    simulator. For real footage it is the caption produced by the VLM. Either
    way, everything downstream only depends on this text plus any structured
    detections a VLM already returned.
    """

    frame_id: int
    ts: datetime
    mission_id: str | None = None
    description: str
    source: str = "sim"
    image_path: str | None = None
    # Structured objects returned directly by a VLM (optional).
    vlm_objects: list[dict[str, Any]] | None = None
    # Ground truth from the simulator, used only by the evaluator.
    truth: list[dict[str, Any]] | None = Field(default=None, exclude=True)


class Detection(BaseModel):
    """An object or activity recognised in one frame."""

    frame_id: int
    ts: datetime
    object_class: str                    # vehicle | person | animal | package | hazard
    subtype: str | None = None           # pickup_truck, sedan, van, dog, fire ...
    color: str | None = None
    make: str | None = None
    model: str | None = None
    plate: str | None = None
    descriptors: list[str] = Field(default_factory=list)  # clothing, carried items
    action: str | None = None
    count: int = 1
    zone: str | None = None
    zone_source: str | None = None       # "caption" | "geo"
    confidence: float = 0.8
    entity_id: str | None = None         # filled in by the tracker
    text: str = ""                       # the clause this was parsed from

    @property
    def label(self) -> str:
        return describe(self.object_class, self.subtype, self.color, self.make, self.model, self.descriptors)


class Visit(BaseModel):
    start: datetime
    end: datetime
    zones: list[str] = Field(default_factory=list)
    frames: int = 0


class Entity(BaseModel):
    """A tracked real-world thing (one truck, one person) across many frames."""

    entity_id: str
    object_class: str
    subtype: str | None = None
    color: str | None = None
    make: str | None = None
    model: str | None = None
    plate: str | None = None
    descriptors: list[str] = Field(default_factory=list)
    first_seen: datetime
    last_seen: datetime
    last_zone: str | None = None
    zone_since: datetime | None = None
    sightings: int = 0
    visits: list[Visit] = Field(default_factory=list)
    allowlisted: str | None = None
    watchlisted: str | None = None
    actions: list[str] = Field(default_factory=list)

    @property
    def label(self) -> str:
        return describe(self.object_class, self.subtype, self.color, self.make, self.model, self.descriptors)

    def dwell_s(self, now: datetime | None = None) -> float:
        if self.zone_since is None:
            return 0.0
        end = self.last_seen if now is None else min(now, self.last_seen)
        return max(0.0, (end - self.zone_since).total_seconds())


class Event(BaseModel):
    """A state change worth logging (arrival, zone change, departure ...)."""

    ts: datetime
    kind: str
    message: str
    entity_id: str | None = None
    zone: str | None = None
    frame_id: int | None = None


class Alert(BaseModel):
    alert_id: str
    rule_id: str
    ts: datetime
    severity: Severity
    category: str                        # security | safety
    title: str
    message: str
    zone: str | None = None
    entity_id: str | None = None
    frame_ids: list[int] = Field(default_factory=list)
    recommendation: str | None = None
    escalation: bool = False


# --------------------------------------------------------------------------- helpers

_SUBTYPE_WORDS = {
    "pickup_truck": "pickup",
    "box_truck": "box truck",
    "suv": "SUV",
}


def describe(
    object_class: str,
    subtype: str | None = None,
    color: str | None = None,
    make: str | None = None,
    model: str | None = None,
    descriptors: list[str] | None = None,
) -> str:
    """Human readable label, e.g. 'Blue Ford F150' or 'Person in dark hoodie'."""
    if object_class == "vehicle":
        parts = [color, make, model]
        if not model:
            parts.append(_SUBTYPE_WORDS.get(subtype or "", (subtype or "vehicle").replace("_", " ")))
        text = " ".join(p for p in parts if p)
        return text[:1].upper() + text[1:]
    if object_class == "person":
        worn = [d for d in (descriptors or []) if not d.startswith("carrying ")]
        carried = [d for d in (descriptors or []) if d.startswith("carrying ")]
        base = "Person"
        if worn:
            base += f" in {worn[0]}"
        if carried:
            base += f" {carried[0]}"
        return base
    noun = (subtype or object_class).replace("_", " ")
    text = f"{color} {noun}" if color else noun
    return text[:1].upper() + text[1:]
