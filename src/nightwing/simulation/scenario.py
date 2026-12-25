"""Scenario files: missions, scripted actors, telemetry faults and expected alerts."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Step:
    at: datetime
    zone: str
    action: str | None


@dataclass
class Appearance:
    steps: list[Step]
    end: datetime

    def state(self, ts: datetime) -> Step | None:
        if not self.steps or ts < self.steps[0].at or ts >= self.end:
            return None
        current = self.steps[0]
        for step in self.steps:
            if step.at <= ts:
                current = step
            else:
                break
        return current


@dataclass
class Actor:
    id: str
    kind: str
    attrs: dict[str, Any]
    appearances: list[Appearance]

    def state(self, ts: datetime) -> Step | None:
        for app in self.appearances:
            st = app.state(ts)
            if st:
                return st
        return None


@dataclass
class Anomaly:
    start: datetime
    duration_s: float
    type: str
    value: float

    def active(self, ts: datetime) -> bool:
        return self.start <= ts < self.start + timedelta(seconds=self.duration_s)


@dataclass
class MissionPlan:
    id: str
    start: datetime
    route: list[tuple[str, float]]


@dataclass
class ExpectedAlert:
    rule: str
    at: datetime


@dataclass
class Scenario:
    name: str
    description: str
    start: datetime
    end: datetime
    seed: int
    frame_interval_s: float
    patrol_altitude_m: float
    noise: dict[str, float]
    missions: list[MissionPlan]
    actors: list[Actor]
    anomalies: list[Anomaly]
    expected_alerts: list[ExpectedAlert] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> Scenario:
        return cls.from_dict(yaml.safe_load(Path(path).read_text()))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Scenario:
        start = datetime.fromisoformat(d["start"])
        end = start + timedelta(hours=float(d.get("duration_h", 24)))
        clock = _Clock(start)
        routes = {name: [(leg[0], float(leg[1])) for leg in legs] for name, legs in d.get("routes", {}).items()}

        missions: list[MissionPlan] = []
        for m in d.get("missions", []):
            route = routes[m["route"]]
            if "every_min" in m:
                t = clock(m.get("from", "00:00"))
                stop = clock(m["to"]) if "to" in m else end
                n = 0
                while t <= stop and t < end:
                    missions.append(MissionPlan(f"{m['route']}-{t:%m%d-%H%M}", t, route))
                    t += timedelta(minutes=float(m["every_min"]))
                    n += 1
            else:
                t = clock(m["at"])
                missions.append(MissionPlan(m.get("id", f"{m['route']}-{t:%m%d-%H%M}"), t, route))
        missions.sort(key=lambda mp: (mp.start, 0 if "night" in mp.id else 1))

        actors = []
        for a in d.get("actors", []):
            apps = []
            for app in a["appearances"]:
                steps = [Step(clock(s["at"]), s["zone"], s.get("action")) for s in app["steps"]]
                steps.sort(key=lambda s: s.at)
                apps.append(Appearance(steps, clock(app["end"], after=steps[0].at)))
            actors.append(Actor(a["id"], a["kind"], a.get("attrs", {}), apps))

        anomalies = [Anomaly(clock(x["at"]), float(x["duration_s"]), x["type"], float(x["value"]))
                     for x in d.get("anomalies", [])]
        expected = [ExpectedAlert(x["rule"], clock(x["at"])) for x in d.get("expected_alerts", [])]

        return cls(
            name=d.get("name", "scenario"), description=d.get("description", ""), start=start, end=end,
            seed=int(d.get("seed", 0)), frame_interval_s=float(d.get("frame_interval_s", 4)),
            patrol_altitude_m=float(d.get("patrol_altitude_m", 35)), noise=d.get("noise", {}),
            missions=missions, actors=actors, anomalies=anomalies, expected_alerts=expected,
        )


class _Clock:
    """Resolves 'HH:MM' strings against the scenario start, rolling over midnight."""

    def __init__(self, start: datetime):
        self.start = start

    def __call__(self, value: str, after: datetime | None = None) -> datetime:
        value = str(value)
        if "T" in value:
            return datetime.fromisoformat(value)
        parts = [int(p) for p in value.split(":")]
        hh, mm, ss = (parts + [0, 0])[:3]
        t = self.start.replace(hour=hh, minute=mm, second=ss, microsecond=0)
        if t < self.start:
            t += timedelta(days=1)
        if after is not None and t <= after:
            t += timedelta(days=1)
        return t
