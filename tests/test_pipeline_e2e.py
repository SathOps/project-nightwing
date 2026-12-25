"""End-to-end: the simulated day, dynamic/dirty inputs and emergency responses."""

import random
from datetime import datetime, timedelta

from nightwing.evaluation import evaluate
from nightwing.indexing.store import FrameIndex
from nightwing.models import FlightMode, Frame, Severity, Telemetry
from nightwing.pipeline.runner import Pipeline
from nightwing.simulation.simulator import Simulator


def test_truck_logged_correctly(day_run):
    pipe, _ = day_run
    msgs = [e.message for e in pipe.events]
    assert "Blue Ford F150 first seen at main gate, 08:01." in msgs
    assert "Blue Ford F150 spotted at garage, 08:31." in msgs


def test_f150_entered_twice(day_run):
    pipe, _ = day_run
    (f150,) = [e for e in pipe.tracker.entities.values() if e.model == "F150"]
    assert [v.start.strftime("%H:%M") for v in f150.visits] == ["08:01", "17:30"]


def test_every_expected_alert_fires_and_nothing_else(day_run, scenario):
    pipe, rec = day_run
    rep = evaluate(scenario, rec.records, pipe.alerts, merges=pipe.tracker.merges).alerts
    assert rep["misses"] == [] and rep["unexpected"] == []


def test_emergency_responses_are_critical_with_recommendations(day_run):
    pipe, _ = day_run
    crit = {a.rule_id: a for a in pipe.alerts if a.severity == Severity.CRITICAL}
    assert {"hazard", "perimeter_breach", "geofence_breach", "loitering"} <= set(crit)
    assert "fire service" in crit["hazard"].recommendation
    assert all(a.recommendation for a in crit.values())


def test_entity_resolution_quality(day_run, scenario):
    pipe, rec = day_run
    ent = evaluate(scenario, rec.records, pipe.alerts, merges=pipe.tracker.merges).entity
    assert ent["purity"] == 1.0
    assert max(ent["entities_per_actor"].values()) == 1


def test_real_time_latency_budget(day_run):
    pipe, _ = day_run
    s = pipe.stats.summary()
    assert s["frame_latency_p95_ms"] < 20      # far inside a 4 s frame interval


# ---------------------------------------------------------------- dynamic inputs
def _stream(prop, scenario, hours=3):
    end = scenario.start + timedelta(hours=hours)
    return [x for x in Simulator(scenario, prop).stream() if x.ts < end]


def _run(prop, items, **kw):
    pipe = Pipeline(prop, FrameIndex(":memory:"), **kw)
    pipe.run(items)
    return pipe


def test_shuffled_delivery_is_reordered(prop, scenario):
    items = _stream(prop, scenario)
    baseline = _run(prop, items)
    rng = random.Random(1)
    jittered = items[:]
    # swap neighbours to simulate a network delivering a few seconds out of order
    for i in range(0, len(jittered) - 1, 3):
        if rng.random() < 0.5:
            jittered[i], jittered[i + 1] = jittered[i + 1], jittered[i]
    shuffled = _run(prop, jittered)
    assert [a.message for a in shuffled.alerts] == [a.message for a in baseline.alerts]
    assert shuffled.stats.frames == baseline.stats.frames


def test_duplicate_frames_are_dropped(prop, scenario):
    items = _stream(prop, scenario, hours=1)
    frames = [x for x in items if isinstance(x, Frame)]
    pipe = _run(prop, items + frames[:50])
    assert pipe.stats.duplicates == 50


def test_missing_telemetry_still_processes_frames(prop, scenario):
    items = [x for x in _stream(prop, scenario, hours=4) if not isinstance(x, Telemetry)]
    pipe = _run(prop, items)
    assert pipe.stats.frames > 0 and pipe.stats.stale_telemetry == pipe.stats.frames
    assert pipe.stats.geo_zoned == 0      # nothing to project from, captions carry the zone
    assert any(e.model == "F150" for e in pipe.tracker.entities.values())


def test_garbage_captions_do_not_crash(prop):
    ts = datetime(2026, 11, 30, 12)
    junk = ["", "   ", "Frame 9:", "@@@###", "x" * 5000, "nan", "a a a a the the of"]
    pipe = _run(prop, [Frame(frame_id=i, ts=ts + timedelta(seconds=i), description=t) for i, t in enumerate(junk, 1)])
    assert pipe.stats.frames == len(junk) and pipe.stats.detections == 0


def test_geo_projection_zones_captions_without_place(prop):
    ts = datetime(2026, 11, 30, 23, 30)
    cx, cy = prop.zones["warehouse"].centroid
    tel = Telemetry(ts=ts, mode=FlightMode.HOLD, x_m=cx - 35, y_m=cy, alt_m=35, heading_deg=90, gimbal_pitch_deg=-45)
    fr = Frame(frame_id=1, ts=ts, description="Frame 1: a person crouching low.")
    pipe = _run(prop, [tel, fr])
    (d,) = pipe.tracker.entities.values()
    assert d.last_zone == "warehouse"
    assert pipe.stats.geo_zoned == 1
