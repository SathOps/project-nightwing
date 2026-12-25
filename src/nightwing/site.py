"""Property model and the geometry that ties telemetry to places on the site.

The most useful trick here is `camera_ground_point`: given the drone's position,
altitude, heading and gimbal pitch we project the optical axis onto the ground
and look up which zone the camera is pointing at. That lets us attach a zone to
a detection even when the caption doesn't mention one ("a person walking"),
which is the normal case for real VLM output.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field, fields
from datetime import datetime, time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml

from .config import ConfigError, property_path
from .models import Detection, Entity, Telemetry

EARTH_M_PER_DEG = 111_320.0

Point = tuple[float, float]


@dataclass(frozen=True)
class Zone:
    key: str
    name: str
    kind: str
    polygon: tuple[Point, ...]

    @property
    def centroid(self) -> Point:
        xs = [p[0] for p in self.polygon]
        ys = [p[1] for p in self.polygon]
        return (sum(xs) / len(xs), sum(ys) / len(ys))

    def contains(self, x: float, y: float) -> bool:
        return point_in_polygon((x, y), self.polygon)


@dataclass
class KnownEntity:
    label: str
    match: dict[str, Any]

    def matches(self, ent: Entity | Detection) -> bool:
        for key, want in self.match.items():
            have = getattr(ent, key, None)
            if key == "descriptors":
                have_set = {d.lower() for d in (have or [])}
                if not all(w.lower() in have_set for w in want):
                    return False
            elif key == "plate":
                if not have or _norm_plate(have) != _norm_plate(want):
                    return False
            elif have is None or str(have).lower() != str(want).lower():
                return False
        return True


@dataclass
class FlightLimits:
    max_altitude_m: float = 60
    min_battery_pct: float = 25
    critical_battery_pct: float = 15
    max_wind_mps: float = 12
    min_gps_sats: int = 6
    min_link_quality: float = 0.35


@dataclass
class PropertyMap:
    name: str
    origin_lat: float
    origin_lon: float
    zones: dict[str, Zone]
    geofence: tuple[Point, ...]
    dock: Point = (0.0, 0.0)
    quiet_start: time = time(22, 0)
    quiet_end: time = time(6, 0)
    limits: FlightLimits = field(default_factory=FlightLimits)
    allowlist: list[KnownEntity] = field(default_factory=list)
    watchlist: list[KnownEntity] = field(default_factory=list)
    timezone: str = "UTC"

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, path: str | Path | None = None) -> PropertyMap:
        p = Path(path) if path else property_path()
        try:
            data = yaml.safe_load(p.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise ConfigError(f"cannot read {p}: {exc}") from exc
        try:
            return cls.from_dict(data)
        except ConfigError as exc:
            raise ConfigError(f"{p}: {exc}") from exc

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PropertyMap:
        """Build and validate a site. Raises ConfigError naming everything that is wrong."""
        problems = _property_problems(data)
        if problems:
            raise ConfigError("; ".join(problems))
        zones = {
            key: Zone(
                key=key,
                name=z.get("name", key.replace("_", " ")),
                kind=z.get("kind", "open"),
                polygon=tuple(tuple(map(float, p)) for p in z["polygon"]),
            )
            for key, z in data["zones"].items()
        }
        quiet = data.get("quiet_hours") or {}
        return cls(
            name=data.get("name", "Property"),
            origin_lat=float(data["origin"]["lat"]),
            origin_lon=float(data["origin"]["lon"]),
            zones=zones,
            geofence=tuple(tuple(map(float, p)) for p in data["geofence"]),
            dock=(float(data.get("dock", {}).get("x", 0)), float(data.get("dock", {}).get("y", 0))),
            quiet_start=_parse_hhmm(quiet.get("start", "22:00")),
            quiet_end=_parse_hhmm(quiet.get("end", "06:00")),
            limits=FlightLimits(**(data.get("flight_limits") or {})),
            allowlist=[KnownEntity(**e) for e in data.get("allowlist") or []],
            watchlist=[KnownEntity(**e) for e in data.get("watchlist") or []],
            timezone=data.get("timezone", "UTC"),
        )

    # ----------------------------------------------------------------- geometry
    def zone_at(self, x: float, y: float) -> str | None:
        for key, zone in self.zones.items():
            if zone.contains(x, y):
                return key
        return None

    def zone_name(self, key: str | None) -> str:
        if key is None:
            return "unknown area"
        zone = self.zones.get(key)
        return zone.name if zone else key.replace("_", " ")

    def zones_of_kind(self, kind: str) -> list[str]:
        return [k for k, z in self.zones.items() if z.kind == kind]

    def inside_geofence(self, x: float, y: float) -> bool:
        return point_in_polygon((x, y), self.geofence)

    def to_latlon(self, x: float, y: float) -> tuple[float, float]:
        lat = self.origin_lat + y / EARTH_M_PER_DEG
        lon = self.origin_lon + x / (EARTH_M_PER_DEG * math.cos(math.radians(self.origin_lat)))
        return lat, lon

    def to_local(self, lat: float, lon: float) -> Point:
        y = (lat - self.origin_lat) * EARTH_M_PER_DEG
        x = (lon - self.origin_lon) * EARTH_M_PER_DEG * math.cos(math.radians(self.origin_lat))
        return x, y

    def camera_zone(self, t: Telemetry | None) -> str | None:
        if t is None or not t.mode.airborne:
            return None
        gx, gy = camera_ground_point(t.x_m, t.y_m, t.alt_m, t.heading_deg, t.gimbal_pitch_deg)
        return self.zone_at(gx, gy)

    # -------------------------------------------------------------------- time
    def to_local_time(self, ts: datetime) -> datetime:
        """Timestamps inside the pipeline are naive site-local time, because quiet hours are.

        Anything that carries a UTC offset is converted; a naive value is taken as already local.
        """
        if ts.tzinfo is None:
            return ts
        return ts.astimezone(ZoneInfo(self.timezone)).replace(tzinfo=None)

    def is_quiet(self, ts: datetime) -> bool:
        now = ts.time()
        if self.quiet_start <= self.quiet_end:
            return self.quiet_start <= now < self.quiet_end
        return now >= self.quiet_start or now < self.quiet_end

    # ----------------------------------------------------------- known entities
    def allowlisted(self, ent: Entity | Detection) -> str | None:
        return next((k.label for k in self.allowlist if k.matches(ent)), None)

    def watchlisted(self, ent: Entity | Detection) -> str | None:
        return next((k.label for k in self.watchlist if k.matches(ent)), None)

    def describe(self) -> str:
        zones = ", ".join(f"{z.name} ({z.kind})" for z in self.zones.values())
        return (
            f"{self.name}. Zones: {zones}. Quiet hours {self.quiet_start:%H:%M}-{self.quiet_end:%H:%M}. "
            f"Known vehicles/people: {', '.join(k.label for k in self.allowlist) or 'none'}."
        )


# --------------------------------------------------------------------- functions

def point_in_polygon(pt: Point, poly: Iterable[Point]) -> bool:
    """Even-odd ray casting. Points on the boundary count as inside."""
    x, y = pt
    poly = list(poly)
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        # boundary check (on segment)
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if abs(cross) < 1e-9 and min(x1, x2) - 1e-9 <= x <= max(x1, x2) + 1e-9 and min(y1, y2) - 1e-9 <= y <= max(y1, y2) + 1e-9:
            return True
        if (y1 > y) != (y2 > y):
            x_int = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_int:
                inside = not inside
    return inside


def camera_ground_point(x: float, y: float, alt_m: float, heading_deg: float, pitch_deg: float) -> Point:
    """Where the camera's optical axis meets flat ground.

    heading: degrees clockwise from north. pitch: 0 = horizon, -90 = nadir.
    Pitches shallower than -5 degrees are clamped so the ray always lands.
    """
    pitch = min(-5.0, pitch_deg)
    horizontal = alt_m / math.tan(math.radians(-pitch))
    h = math.radians(heading_deg)
    return x + horizontal * math.sin(h), y + horizontal * math.cos(h)


def bearing_deg(x1: float, y1: float, x2: float, y2: float) -> float:
    return (math.degrees(math.atan2(x2 - x1, y2 - y1)) + 360.0) % 360.0


def _parse_hhmm(value: str) -> time:
    hh, mm = str(value).split(":")
    return time(int(hh), int(mm))


_MATCH_KEYS = {"object_class", "subtype", "color", "make", "model", "plate", "descriptors"}


def _property_problems(data: Any) -> list[str]:
    if not isinstance(data, dict):
        return ["the file is empty or not a YAML mapping"]
    out: list[str] = []

    def polygon(name: str, value: Any) -> None:
        try:
            pts = [(float(x), float(y)) for x, y in value]
        except (TypeError, ValueError):
            out.append(f"{name} must be a list of [x, y] pairs in metres")
            return
        if len(pts) < 3:
            out.append(f"{name} needs at least 3 points, has {len(pts)}")

    origin = data.get("origin")
    try:
        lat, lon = float(origin["lat"]), float(origin["lon"])
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            out.append(f"origin ({lat}, {lon}) is not a valid latitude/longitude")
    except (TypeError, KeyError, ValueError):
        out.append("origin must have numeric lat and lon")

    zones = data.get("zones")
    if not isinstance(zones, dict) or not zones:
        out.append("zones must define at least one zone")
    else:
        for key, z in zones.items():
            polygon(f"zones.{key}.polygon", z.get("polygon") if isinstance(z, dict) else None)
    polygon("geofence", data.get("geofence"))

    known_limits = {f.name for f in fields(FlightLimits)}
    limits = data.get("flight_limits") or {}
    for key, value in limits.items():
        if key not in known_limits:
            out.append(f"flight_limits.{key} is not a known limit (expected {', '.join(sorted(known_limits))})")
        elif not isinstance(value, (int, float)):
            out.append(f"flight_limits.{key} must be a number")

    quiet = data.get("quiet_hours") or {}
    for edge in ("start", "end"):
        if edge in quiet:
            try:
                _parse_hhmm(quiet[edge])
            except ValueError:
                out.append(f'quiet_hours.{edge} must be a quoted "HH:MM" string, got {quiet[edge]!r}')
    try:
        ZoneInfo(str(data.get("timezone", "UTC")))
    except (ValueError, OSError, LookupError):
        out.append(f"timezone {data.get('timezone')!r} is not an IANA name such as Europe/London")

    for group in ("allowlist", "watchlist"):
        for i, e in enumerate(data.get(group) or []):
            match = e.get("match") if isinstance(e, dict) else None
            if not isinstance(match, dict) or not match or "label" not in e:
                out.append(f"{group}[{i}] needs a label and a non-empty match")
                continue
            for key in sorted(set(match) - _MATCH_KEYS):
                out.append(f"{group}[{i}].match.{key} is not an attribute (expected {', '.join(sorted(_MATCH_KEYS))})")
    return out


def _norm_plate(p: str) -> str:
    return "".join(ch for ch in p.upper() if ch.isalnum())
