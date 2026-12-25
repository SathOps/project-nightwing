"""Deterministic drone + camera simulator.

Produces two time-ordered streams, exactly like a real dock would:

* telemetry at 1 Hz while airborne (and once a minute while docked)
* frames every `frame_interval_s` while airborne, each with a text description
  of whatever is inside the camera footprint

The flight model is intentionally simple (constant-speed transit, hover with
the gimbal at -45 degrees aimed at the zone being inspected) but it is
physically consistent: the zone a frame describes is the zone the projected
camera ray actually lands in, so geo-referencing can be tested end to end.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta

from ..models import FlightMode, Frame, Telemetry
from ..site import PropertyMap, bearing_deg, camera_ground_point
from .captions import CaptionWriter
from .scenario import MissionPlan, Scenario

CRUISE_MPS = 8.0
CLIMB_MPS = 3.0
DESCENT_MPS = 2.0
HOLD_PITCH = -45.0
TRANSIT_PITCH = -40.0
DRAIN_PER_S = 0.025        # % battery per second airborne (~65 min endurance)
CHARGE_PER_S = 0.06        # % per second docked
DOCKED_SAMPLE_S = 60


@dataclass
class _State:
    t: datetime
    x: float = 0.0
    y: float = 0.0
    alt: float = 0.0
    heading: float = 0.0
    pitch: float = -90.0
    speed: float = 0.0
    battery: float = 100.0
    mode: FlightMode = FlightMode.DOCKED
    mission: str | None = None


class Simulator:
    def __init__(self, scenario: Scenario, prop: PropertyMap):
        self.sc = scenario
        self.prop = prop
        self.rng = random.Random(scenario.seed)
        self.captions = CaptionWriter(prop, scenario, self.rng)
        self._frame_id = 0
        self._last_frame_t: datetime | None = None

    # ------------------------------------------------------------------ public
    def stream(self) -> Iterator[Telemetry | Frame]:
        """Telemetry and frames interleaved in timestamp order (telemetry first on ties).

        The flight model already emits in time order, so this is a lazy generator:
        a multi-day scenario never has to sit in memory.
        """
        yield from self._run()

    def generate(self) -> tuple[list[Telemetry], list[Frame]]:
        tel: list[Telemetry] = []
        frames: list[Frame] = []
        for item in self._run():
            (tel if isinstance(item, Telemetry) else frames).append(item)
        return tel, frames

    # --------------------------------------------------------------- internals
    def _run(self) -> Iterator[Telemetry | Frame]:
        st = _State(t=self.sc.start, x=self.prop.dock[0], y=self.prop.dock[1])
        for plan in self.sc.missions:
            if plan.start < st.t or plan.start >= self.sc.end:
                continue  # previous sortie still airborne, or outside the window
            yield from self._docked_until(st, plan.start)
            yield from self._fly(st, plan)
        yield from self._docked_until(st, self.sc.end)

    def _docked_until(self, st: _State, until: datetime) -> Iterator[Telemetry]:
        st.mode, st.alt, st.speed, st.pitch, st.mission = FlightMode.DOCKED, 0.0, 0.0, -90.0, None
        st.x, st.y = self.prop.dock
        while st.t < until:
            yield self._telemetry(st)
            step = min(DOCKED_SAMPLE_S, (until - st.t).total_seconds())
            st.battery = min(100.0, st.battery + CHARGE_PER_S * step)
            st.t += timedelta(seconds=step)

    def _fly(self, st: _State, plan: MissionPlan) -> Iterator[Telemetry | Frame]:
        st.mission = plan.id
        alt = self.sc.patrol_altitude_m
        # takeoff
        st.mode = FlightMode.TAKEOFF
        while st.alt < alt:
            st.alt = min(alt, st.alt + CLIMB_MPS)
            st.pitch, st.speed = -90.0, CLIMB_MPS
            yield from self._tick(st)
        # legs
        for zone_key, hold_s in plan.route:
            zone = self.prop.zones[zone_key]
            cx, cy = zone.centroid
            hx, hy = self._hover_point(cx, cy, alt)
            st.mode = FlightMode.TRANSIT
            yield from self._transit(st, hx, hy)
            st.mode = FlightMode.HOLD
            st.heading = bearing_deg(st.x, st.y, cx, cy)
            st.pitch = HOLD_PITCH
            st.speed = 0.0
            for _ in range(int(hold_s)):
                yield from self._tick(st)
        # return and land
        st.mode = FlightMode.RTB
        yield from self._transit(st, *self.prop.dock)
        st.mode = FlightMode.LANDING
        while st.alt > 0:
            st.alt = max(0.0, st.alt - DESCENT_MPS)
            st.pitch, st.speed = -90.0, DESCENT_MPS
            yield from self._tick(st)

    def _transit(self, st: _State, tx: float, ty: float) -> Iterator[Telemetry | Frame]:
        dist = math.hypot(tx - st.x, ty - st.y)
        if dist < 0.5:
            return
        st.heading = bearing_deg(st.x, st.y, tx, ty)
        st.pitch, st.speed = TRANSIT_PITCH, CRUISE_MPS
        steps = max(1, int(math.ceil(dist / CRUISE_MPS)))
        dx, dy = (tx - st.x) / steps, (ty - st.y) / steps
        for _ in range(steps):
            st.x += dx
            st.y += dy
            yield from self._tick(st)

    def _hover_point(self, cx: float, cy: float, alt: float) -> tuple[float, float]:
        standoff = alt / math.tan(math.radians(-HOLD_PITCH))
        dx, dy = cx - self.prop.dock[0], cy - self.prop.dock[1]
        d = math.hypot(dx, dy) or 1.0
        return cx - standoff * dx / d, cy - standoff * dy / d

    def _tick(self, st: _State) -> Iterator[Telemetry | Frame]:
        """Advance one second: emit telemetry, maybe a frame, drain battery."""
        yield self._telemetry(st)
        if self._last_frame_t is None or (st.t - self._last_frame_t).total_seconds() >= self.sc.frame_interval_s:
            if st.mode in (FlightMode.TRANSIT, FlightMode.HOLD, FlightMode.RTB):
                yield self._frame(st)
                self._last_frame_t = st.t
        st.battery = max(0.0, st.battery - DRAIN_PER_S)
        st.t += timedelta(seconds=1)

    def _telemetry(self, st: _State) -> Telemetry:
        x, y, alt, battery = st.x, st.y, st.alt, st.battery
        wind = 2.0 + 1.5 * math.sin(st.t.timestamp() / 900.0) + self.rng.uniform(-0.4, 0.4)
        sats, link = 14 + self.rng.randint(-2, 2), 0.95 - self.rng.uniform(0, 0.08)
        airborne = st.mode.airborne
        for a in self.sc.anomalies:
            if not (airborne and a.active(st.t)):
                continue
            if a.type == "wind":
                wind = a.value + self.rng.uniform(-0.5, 0.5)
            elif a.type == "gps":
                sats = int(a.value)
            elif a.type == "link":
                link = a.value
            elif a.type == "altitude":
                alt = a.value
            elif a.type == "drift":
                x = x + a.value
            elif a.type == "battery_fault":
                battery = min(battery, a.value)
        lat, lon = self.prop.to_latlon(x, y)
        return Telemetry(
            ts=st.t, mission_id=st.mission, mode=st.mode, x_m=round(x, 2), y_m=round(y, 2),
            lat=round(lat, 7), lon=round(lon, 7), alt_m=round(alt, 1), heading_deg=round(st.heading, 1),
            speed_mps=st.speed, gimbal_pitch_deg=st.pitch, battery_pct=round(battery, 1),
            gps_sats=sats, wind_mps=round(max(0.0, wind), 1), link_quality=round(link, 2),
        )

    def _frame(self, st: _State) -> Frame:
        self._frame_id += 1
        gx, gy = camera_ground_point(st.x, st.y, st.alt, st.heading, st.pitch)
        zone = self.prop.zone_at(gx, gy)
        text, truth = self.captions.describe(st.t, zone)
        return Frame(
            frame_id=self._frame_id, ts=st.t, mission_id=st.mission,
            description=f"Frame {self._frame_id}: {text}", source="sim", truth=truth,
        )
