"""Entity resolution, visits, dwell and the alert rules."""

from datetime import datetime, timedelta

from nightwing.models import Detection, FlightMode, Frame, Severity, Telemetry
from nightwing.rules.engine import RuleEngine
from nightwing.tracking.tracker import Tracker

T0 = datetime(2026, 11, 30, 23, 55)


def det(ts, **kw) -> Detection:
    base = dict(frame_id=1, ts=ts, object_class="vehicle", confidence=0.9)
    base.update(kw)
    return Detection(**base)


def frame(fid, ts) -> Frame:
    return Frame(frame_id=fid, ts=ts, description="")


def feed(tracker, engine, items):
    """items: list of (ts, Detection). Returns all alerts raised."""
    alerts = []
    for i, (ts, d) in enumerate(items, start=1):
        d.frame_id = i
        tracker.update([d], ts)
        alerts += engine.on_frame(frame(i, ts), [d], tracker)
    return alerts


# --------------------------------------------------------------------- tracker
def test_same_truck_twice_is_one_entity_with_two_visits(prop):
    tr = Tracker(prop)
    t1, t2 = datetime(2026, 11, 30, 8, 1), datetime(2026, 11, 30, 17, 30)
    tr.update([det(t1, color="blue", make="Ford", model="F150", subtype="pickup_truck", action="entering", zone="main_gate")], t1)
    tr.update([det(t1 + timedelta(minutes=60), color="blue", make="Ford", model="F150", action="exiting", zone="main_gate")],
              t1 + timedelta(minutes=60))
    tr.update([det(t2, color="blue", make="Ford", model="F150", action="entering", zone="main_gate")], t2)
    (ent,) = tr.entities.values()
    assert ent.label == "Blue Ford F150"
    assert [v.start for v in ent.visits] == [t1, t2]


def test_partial_description_matches_known_entity(prop):
    tr = Tracker(prop)
    t = datetime(2026, 11, 30, 9, 0)
    tr.update([det(t, color="blue", make="Ford", model="F150", subtype="pickup_truck", zone="garage", action="parked")], t)
    tr.update([det(t + timedelta(minutes=30), color="blue", subtype="pickup_truck", zone="garage")], t + timedelta(minutes=30))
    assert len(tr.entities) == 1


def test_conflicting_colour_makes_a_new_entity(prop):
    tr = Tracker(prop)
    t = datetime(2026, 11, 30, 9, 0)
    tr.update([det(t, color="blue", model="F150", make="Ford")], t)
    tr.update([det(t, color="red", model="F150", make="Ford")], t + timedelta(seconds=4))
    assert len(tr.entities) == 2


def test_attributeless_fragment_is_consolidated(prop):
    tr = Tracker(prop)
    t = datetime(2026, 11, 30, 23, 0)
    tr.update([det(t, color="white", make="Tesla", model="Model 3", subtype="sedan", zone="parking", action="moving")], t)
    # IR frames an hour later: no colour or badge, and the car was not marked as parked
    for k in range(3):
        ts = t + timedelta(minutes=61, seconds=4 * k)
        tr.update([det(ts, subtype="sedan", zone="parking", action="parked")], ts)
    ts = t + timedelta(minutes=62)
    tr.update([det(ts, color="white", make="Tesla", model="Model 3", subtype="sedan", zone="parking", action="parked")], ts)
    assert len(tr.entities) == 2
    merges = tr.consolidate()
    assert len(merges) == 1 and len(tr.entities) == 1
    assert next(iter(tr.entities.values())).sightings == 5


def test_allowlist_and_watchlist_flags(prop):
    tr = Tracker(prop)
    t = datetime(2026, 11, 30, 9, 0)
    tr.update([det(t, color="white", make="Tesla", model="Model 3")], t)
    tr.update([det(t, color="grey", make="Hyundai", model="Creta", plate="MH14 KD 7781")], t)
    tesla, creta = tr.entities.values()
    assert tesla.allowlisted and not tesla.watchlisted
    assert creta.watchlisted


# ----------------------------------------------------------------------- rules
def test_alert_triggered_for_loitering_at_midnight(prop):
    tr, eng = Tracker(prop), RuleEngine(prop)
    start = datetime(2026, 11, 30, 23, 56)
    items = [(start + timedelta(seconds=4 * i),
              det(start + timedelta(seconds=4 * i), object_class="person", descriptors=["dark hoodie"],
                  action="standing", zone="main_gate")) for i in range(0, 76)]  # 23:56:00 .. 00:01:00
    alerts = feed(tr, eng, items)
    loiter = [a for a in alerts if a.rule_id == "loitering"]
    assert len(loiter) == 1
    assert loiter[0].message.startswith("Person loitering at main gate, 00:01")
    assert loiter[0].severity == Severity.HIGH
    assert any(a.rule_id == "after_hours_person" for a in alerts)


def test_loitering_escalates_once(prop):
    tr, eng = Tracker(prop), RuleEngine(prop)
    items = [(T0 + timedelta(seconds=4 * i), det(T0 + timedelta(seconds=4 * i), object_class="person",
                                                  descriptors=["dark hoodie"], action="standing", zone="main_gate"))
             for i in range(0, 200)]   # 13+ minutes
    loiter = [a for a in feed(tr, eng, items) if a.rule_id == "loitering"]
    assert [a.severity for a in loiter] == [Severity.HIGH, Severity.CRITICAL]
    assert loiter[1].escalation


def test_allowlisted_guard_raises_nothing_after_hours(prop):
    tr, eng = Tracker(prop), RuleEngine(prop)
    items = [(T0 + timedelta(seconds=4 * i), det(T0 + timedelta(seconds=4 * i), object_class="person",
                                                  subtype="guard", descriptors=["security uniform"],
                                                  action="standing", zone="main_gate")) for i in range(150)]
    assert feed(tr, eng, items) == []


def test_single_hallucinated_frame_does_not_alert(prop):
    tr, eng = Tracker(prop), RuleEngine(prop)
    alerts = feed(tr, eng, [(T0, det(T0, object_class="person", zone="backyard", confidence=0.75))])
    assert alerts == []


def test_perimeter_breach_is_critical(prop):
    tr, eng = Tracker(prop), RuleEngine(prop)
    t = datetime(2026, 12, 1, 2, 33)
    alerts = feed(tr, eng, [(t, det(t, object_class="person", action="climbing", zone="east_fence"))])
    assert alerts[0].rule_id == "perimeter_breach" and alerts[0].severity == Severity.CRITICAL
    assert "east fence" in alerts[0].message


def test_repeat_vehicle_alert_names_both_times(prop):
    tr, eng = Tracker(prop), RuleEngine(prop)
    t1, t2 = datetime(2026, 11, 30, 8, 1), datetime(2026, 11, 30, 17, 30)
    kw = dict(color="blue", make="Ford", model="F150", zone="main_gate")
    alerts = feed(tr, eng, [(t1, det(t1, action="entering", **kw)), (t1 + timedelta(hours=1), det(t1 + timedelta(hours=1), action="exiting", **kw)),
                            (t2, det(t2, action="entering", **kw))])
    rep = [a for a in alerts if a.rule_id == "repeat_vehicle"]
    assert len(rep) == 1 and rep[0].message == "Blue Ford F150 entered twice today (08:01, 17:30)."


def test_cooldown_suppresses_duplicates(prop):
    tr, eng = Tracker(prop), RuleEngine(prop)
    t = datetime(2026, 12, 1, 2, 33)
    items = [(t + timedelta(seconds=4 * i), det(t, object_class="person", action="climbing", zone="east_fence"))
             for i in range(20)]
    assert len([a for a in feed(tr, eng, items) if a.rule_id == "perimeter_breach"]) == 1


def tel(ts, **kw):
    base = dict(ts=ts, mode=FlightMode.HOLD, alt_m=35, battery_pct=90, wind_mps=3, gps_sats=14, link_quality=0.95)
    base.update(kw)
    return Telemetry(**base)


def test_low_battery_needs_to_be_sustained_then_escalates(prop):
    eng = RuleEngine(prop)
    t = datetime(2026, 12, 1, 4, 1)
    assert eng.on_telemetry(tel(t, battery_pct=22)) == []           # 1 s: could be a glitch
    assert eng.on_telemetry(tel(t + timedelta(seconds=1), battery_pct=22)) == []
    (a,) = eng.on_telemetry(tel(t + timedelta(seconds=2), battery_pct=22))
    assert a.rule_id == "low_battery" and a.severity == Severity.HIGH and "return to dock" in a.recommendation
    (b,) = eng.on_telemetry(tel(t + timedelta(seconds=3), battery_pct=12))
    assert b.severity == Severity.CRITICAL and b.escalation


def test_safety_rules_ignore_docked_drone(prop):
    eng = RuleEngine(prop)
    t = datetime(2026, 12, 1, 4, 1)
    for i in range(20):
        assert eng.on_telemetry(tel(t + timedelta(seconds=i), mode=FlightMode.DOCKED, battery_pct=5, x_m=500)) == []


def test_geofence_breach(prop):
    eng = RuleEngine(prop)
    t = datetime(2026, 11, 30, 21, 3)
    alerts = [a for i in range(3) for a in eng.on_telemetry(tel(t + timedelta(seconds=i), x_m=101, y_m=3))]
    assert [a.rule_id for a in alerts] == ["geofence_breach"]
