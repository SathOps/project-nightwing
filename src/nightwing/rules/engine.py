"""Deterministic alert rules.

Alerts are the part of the system that has to be fast, predictable and
auditable, so they never wait on an LLM. Rules are declared in
config/rules.yaml and evaluated here on every frame (security rules) and
every telemetry sample (safety rules).

Each rule type is a small evaluator function. Firing goes through one place
(`_fire`) which handles cooldowns, de-duplication and severity escalation.
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

from ..config import ConfigError, rules_path
from ..models import Alert, Detection, Entity, Frame, Severity, Telemetry
from ..site import PropertyMap
from ..tracking.tracker import Tracker

_OPS: dict[str, Callable[[float, float], bool]] = {
    "lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge,
}


class _SafeDict(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


@dataclass
class Rule:
    id: str
    type: str
    category: str
    title: str
    severity: Severity
    message: str
    recommendation: str = ""
    cooldown_s: float = 0
    params: dict[str, Any] = field(default_factory=dict)

    def p(self, key: str, default: Any = None) -> Any:
        return self.params.get(key, default)


class RuleEngine:
    def __init__(self, prop: PropertyMap, rules: list[Rule] | None = None, path: str | Path | None = None):
        self.prop = prop
        self.rules = rules if rules is not None else load_rules(path)
        problems = rule_problems(self.rules, prop)
        if problems:      # a rule that can never fire is worse than one that refuses to load
            raise ConfigError("invalid alert rules: " + "; ".join(problems))
        self._last: dict[tuple, tuple[datetime, Severity]] = {}
        self._sustain: dict[str, datetime] = {}
        self._seq = 0

    def start_after(self, seq: int) -> None:
        """Continue alert numbering after `seq`, so a second run never reuses an id already in the index."""
        self._seq = max(self._seq, seq)

    def forget(self, before: datetime) -> None:
        """Drop cooldown state older than `before` (long-running services)."""
        self._last = {k: v for k, v in self._last.items() if v[0] >= before}

    # ------------------------------------------------------------------ frames
    def on_frame(self, frame: Frame, detections: list[Detection], tracker: Tracker) -> list[Alert]:
        alerts: list[Alert] = []
        for rule in self.rules:
            if rule.category != "security":
                continue
            fn = _FRAME_EVALUATORS.get(rule.type)
            if fn is None:
                continue
            for det in detections:
                ent = tracker.get(det.entity_id) if det.entity_id else None
                if ent is None or not _class_ok(rule, det.object_class):
                    continue
                alert = fn(self, rule, frame, det, ent, tracker)
                if alert:
                    alerts.append(alert)
        return alerts

    # --------------------------------------------------------------- telemetry
    def on_telemetry(self, t: Telemetry) -> list[Alert]:
        alerts: list[Alert] = []
        for rule in self.rules:
            if rule.category != "safety":
                continue
            if not t.mode.airborne:
                self._sustain.pop(rule.id, None)
                continue
            if rule.type == "telemetry":
                value = float(getattr(t, rule.p("field")))
                limit = self._limit(rule.p("limit"))
                breached = _OPS[rule.p("op", "gt")](value, limit)
                ctx = {"value": value, "limit": limit}
            elif rule.type == "geofence":
                breached = not self.prop.inside_geofence(t.x_m, t.y_m)
                ctx = {"x": t.x_m, "y": t.y_m}
            else:
                continue
            if not breached:
                self._sustain.pop(rule.id, None)
                continue
            since = self._sustain.setdefault(rule.id, t.ts)
            if (t.ts - since).total_seconds() + 1 < float(rule.p("sustained_s", 0)):
                continue
            severity = rule.severity
            esc = rule.p("escalate_below")
            if esc is not None and ctx.get("value", 1e9) < self._limit(esc):
                severity = Severity.CRITICAL
            alert = self._fire(rule, (rule.id,), t.ts, severity, ctx)
            if alert:
                alerts.append(alert)
        return alerts

    # ----------------------------------------------------------------- firing
    def _fire(self, rule: Rule, key: tuple, ts: datetime, severity: Severity, ctx: dict[str, Any],
              zone: str | None = None, entity_id: str | None = None, frame_ids: list[int] | None = None) -> Alert | None:
        prev = self._last.get(key)
        escalation = False
        if prev:
            prev_ts, prev_sev = prev
            escalation = severity.rank > prev_sev.rank
            in_cooldown = rule.cooldown_s <= 0 or (ts - prev_ts).total_seconds() < rule.cooldown_s
            if in_cooldown and not escalation:
                return None
        self._last[key] = (ts, severity)
        self._seq += 1
        fields = _SafeDict(time=f"{ts:%H:%M}", zone=self.prop.zone_name(zone) if zone else "site", **ctx)
        message = rule.message.format_map(fields)
        recommendation = rule.recommendation.format_map(fields) if rule.recommendation else None
        title = rule.title + (" (escalated)" if escalation else "")
        return Alert(
            alert_id=f"ALT-{self._seq:04d}", rule_id=rule.id, ts=ts, severity=severity, category=rule.category,
            title=title, message=message, zone=zone, entity_id=entity_id, frame_ids=frame_ids or [],
            recommendation=recommendation, escalation=escalation,
        )

    def _limit(self, spec: Any) -> float:
        if isinstance(spec, str):
            return float(getattr(self.prop.limits, spec))
        return float(spec)


# ------------------------------------------------------------- frame evaluators

def _ctx(ent: Entity, det: Detection, **extra: Any) -> dict[str, Any]:
    return {"label": ent.label, "plate": ent.plate or "unknown", "action": det.action or "", **extra}


def _zone_ok(engine: RuleEngine, rule: Rule, zone: str | None) -> bool:
    zones = rule.p("zones")
    kinds = rule.p("zone_kinds")
    if zones is None and kinds is None:
        return True
    if zone is None:
        return False
    if zones is not None and zone in zones:
        return True
    if kinds is not None:
        z = engine.prop.zones.get(zone)
        return bool(z and z.kind in kinds)
    return False


def _eval_action(engine: RuleEngine, rule: Rule, frame: Frame, det: Detection, ent: Entity, tracker: Tracker):
    if det.action not in rule.p("actions", []):
        return None
    zone = det.zone or ent.last_zone
    if not _zone_ok(engine, rule, zone):
        return None
    return engine._fire(rule, (rule.id, ent.entity_id), det.ts, rule.severity, _ctx(ent, det),
                        zone=zone, entity_id=ent.entity_id, frame_ids=[frame.frame_id])


def _eval_dwell(engine: RuleEngine, rule: Rule, frame: Frame, det: Detection, ent: Entity, tracker: Tracker):
    if rule.p("ignore_allowlisted") and ent.allowlisted:
        return None
    zone = ent.last_zone
    if not _zone_ok(engine, rule, zone):
        return None
    dwell = ent.dwell_s()
    if dwell < float(rule.p("min_dwell_s", 300)):
        return None
    severity = rule.severity
    if rule.p("escalate_after_s") and dwell >= float(rule.p("escalate_after_s")):
        severity = Severity.parse(rule.p("escalate_to", "critical"))
    ctx = _ctx(ent, det, dwell_min=int(dwell // 60))
    return engine._fire(rule, (rule.id, ent.entity_id, zone), det.ts, severity, ctx,
                        zone=zone, entity_id=ent.entity_id, frame_ids=[frame.frame_id])


def _eval_presence(engine: RuleEngine, rule: Rule, frame: Frame, det: Detection, ent: Entity, tracker: Tracker):
    if rule.p("when") == "quiet_hours" and not engine.prop.is_quiet(det.ts):
        return None
    if rule.p("ignore_allowlisted") and ent.allowlisted:
        return None
    if ent.sightings < int(rule.p("min_sightings", 1)) or det.confidence < float(rule.p("min_confidence", 0)):
        return None
    zone = det.zone or ent.last_zone
    if not _zone_ok(engine, rule, zone):
        return None
    return engine._fire(rule, (rule.id, ent.entity_id), det.ts, rule.severity, _ctx(ent, det),
                        zone=zone, entity_id=ent.entity_id, frame_ids=[frame.frame_id])


def _eval_visit_count(engine: RuleEngine, rule: Rule, frame: Frame, det: Detection, ent: Entity, tracker: Tracker):
    if rule.p("ignore_allowlisted") and ent.allowlisted:
        return None
    window = timedelta(hours=float(rule.p("window_h", 24)))
    visits = [v for v in ent.visits if v.start >= det.ts - window]
    n = len(visits)
    if n < int(rule.p("min_visits", 2)):
        return None
    times = ", ".join(f"{v.start:%H:%M}" for v in visits)
    ctx = _ctx(ent, det, visits=_times_word(n), visit_times=times)
    return engine._fire(rule, (rule.id, ent.entity_id, n), det.ts, rule.severity, ctx,
                        zone=det.zone or ent.last_zone, entity_id=ent.entity_id, frame_ids=[frame.frame_id])


def _eval_watchlist(engine: RuleEngine, rule: Rule, frame: Frame, det: Detection, ent: Entity, tracker: Tracker):
    if not ent.watchlisted:
        return None
    ctx = _ctx(ent, det, watch=ent.watchlisted)
    zone = det.zone or ent.last_zone
    return engine._fire(rule, (rule.id, ent.entity_id), det.ts, rule.severity, ctx,
                        zone=zone, entity_id=ent.entity_id, frame_ids=[frame.frame_id])


_FRAME_EVALUATORS = {
    "action": _eval_action,
    "dwell": _eval_dwell,
    "presence": _eval_presence,
    "visit_count": _eval_visit_count,
    "watchlist": _eval_watchlist,
}


def _class_ok(rule: Rule, object_class: str) -> bool:
    want = rule.p("object_class")
    if want is None:
        return True
    if isinstance(want, list):
        return object_class in want
    return object_class == want


def _times_word(n: int) -> str:
    return {1: "once", 2: "twice", 3: "three times"}.get(n, f"{n} times")


# ----------------------------------------------------------------------- loading

_RESERVED = {"id", "type", "title", "severity", "message", "recommendation", "cooldown_s"}

# What each rule type accepts. Anything else in the YAML is reported as a mistake: a misspelt
# key would otherwise fall back to its default, or disable the rule, without anyone noticing.
_COMMON = {"object_class", "zones", "zone_kinds"}
_PARAMS: dict[str, dict[str, set[str]]] = {
    "security": {
        "action": _COMMON | {"actions"},
        "dwell": _COMMON | {"min_dwell_s", "escalate_after_s", "escalate_to", "ignore_allowlisted"},
        "presence": _COMMON | {"when", "min_sightings", "min_confidence", "ignore_allowlisted"},
        "visit_count": _COMMON | {"min_visits", "window_h", "ignore_allowlisted"},
        "watchlist": _COMMON,
    },
    "safety": {
        "telemetry": {"field", "op", "limit", "sustained_s", "escalate_below"},
        "geofence": {"sustained_s"},
    },
}
_FRAME_FIELDS = {"label": "x", "plate": "x", "action": "x"}
_TEMPLATE_FIELDS: dict[str, dict[str, Any]] = {
    "action": _FRAME_FIELDS, "presence": _FRAME_FIELDS,
    "dwell": {**_FRAME_FIELDS, "dwell_min": 1},
    "visit_count": {**_FRAME_FIELDS, "visits": "x", "visit_times": "x"},
    "watchlist": {**_FRAME_FIELDS, "watch": "x"},
    "telemetry": {"value": 1.0, "limit": 1.0}, "geofence": {"x": 1.0, "y": 1.0},
}
_ZONE_KINDS = {"entry", "access", "building", "perimeter", "open"}
_CLASSES = {"vehicle", "person", "animal", "package", "hazard", "object"}


def load_rules(path: str | Path | None = None) -> list[Rule]:
    p = Path(path) if path else rules_path()
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read {p}: {exc}") from exc
    rules: list[Rule] = []
    for category in ("security", "safety"):
        for i, r in enumerate(data.get(category) or []):
            where = f"{p}: {category}[{i}]"
            missing = [k for k in ("id", "type", "message") if not r.get(k)]
            if missing:
                raise ConfigError(f"{where} ({r.get('id', 'no id')}) is missing {', '.join(missing)}")
            try:
                rules.append(Rule(
                    id=r["id"], type=r["type"], category=category, title=r.get("title", r["id"]),
                    severity=Severity.parse(r.get("severity", "medium")), message=r["message"],
                    recommendation=r.get("recommendation", ""), cooldown_s=float(r.get("cooldown_s", 0)),
                    params={k: v for k, v in r.items() if k not in _RESERVED},
                ))
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"{where} ({r['id']}): {exc}") from exc
    return rules


def rule_problems(rules: list[Rule], prop: PropertyMap) -> list[str]:
    """Everything that would make a rule silently useless on this site, as readable messages."""
    out: list[str] = []
    seen: set[str] = set()
    kinds = _ZONE_KINDS | {z.kind for z in prop.zones.values()}
    for r in rules:
        def bad(msg: str, rid: str = r.id) -> None:
            out.append(f"{rid}: {msg}")

        if r.id in seen:
            bad("duplicate rule id")
        seen.add(r.id)
        allowed = _PARAMS.get(r.category, {})
        if r.type not in allowed:
            bad(f"unknown type {r.type!r} for {r.category} rules (expected {', '.join(allowed)})")
            continue
        for key in sorted(set(r.params) - allowed[r.type]):
            bad(f"unknown setting {key!r}")
        for z in r.p("zones") or []:
            if z not in prop.zones:
                bad(f"zone {z!r} is not on the site map")
        for k in r.p("zone_kinds") or []:
            if k not in kinds:
                bad(f"unknown zone kind {k!r} (expected {', '.join(sorted(kinds))})")
        classes = r.p("object_class") or []
        for c in [classes] if isinstance(classes, str) else classes:
            if c not in _CLASSES:
                bad(f"unknown object_class {c!r}")
        if r.type == "action" and not r.p("actions"):
            bad("needs a list of actions")
        if r.p("when") not in (None, "quiet_hours"):
            bad(f"when: {r.p('when')!r} is not supported (only quiet_hours)")
        if r.type == "telemetry":
            if r.p("field") not in Telemetry.model_fields:
                bad(f"unknown telemetry field {r.p('field')!r}")
            if r.p("op", "gt") not in _OPS:
                bad(f"unknown op {r.p('op')!r} (expected {', '.join(_OPS)})")
            for key in ("limit", "escalate_below"):
                spec = r.p(key)
                if spec is None and key == "escalate_below":
                    continue
                if not (hasattr(prop.limits, spec) if isinstance(spec, str) else isinstance(spec, (int, float))):
                    bad(f"{key} {spec!r} is neither a number nor a flight limit from property.yaml")
        for name in ("message", "recommendation"):
            template = getattr(r, name)
            try:
                template.format(time="00:00", zone="x", **_TEMPLATE_FIELDS[r.type])
            except KeyError as exc:
                bad(f"{name} uses {{{exc.args[0]}}}, which {r.type} rules do not provide")
            except (ValueError, IndexError, AttributeError) as exc:
                bad(f"{name} is not a valid template ({exc})")
    return out
