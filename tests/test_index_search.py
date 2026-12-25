"""Frame-by-frame index: storage, structured / natural-language / full-text queries."""

from datetime import datetime

from nightwing.indexing.search import NLQueryParser
from nightwing.indexing.store import FrameIndex
from nightwing.models import Detection, Frame

DAY = datetime(2026, 11, 30, 6, 0)


def test_every_frame_is_indexed_with_timestamp(day_run):
    pipe, rec = day_run
    idx = pipe.index
    assert idx.count("frames") == len(rec.records)
    first = idx.query("SELECT ts FROM frames ORDER BY frame_id LIMIT 1")[0][0]
    assert first.startswith("2026-11-30 06:00")


def test_query_by_object_show_all_truck_events(toolkit):
    pq, res = toolkit.search.natural("show all truck events")
    assert pq.intent == "sightings" and "pickup_truck" in pq.filter.subtypes
    labels = {s.label for s in res}
    assert labels == {"Blue Ford F150"}
    assert {s.start.strftime("%H:%M") for s in res} >= {"08:01", "17:30"}


def test_query_by_time_and_place(toolkit):
    pq, res = toolkit.search.natural("people at the main gate after 10pm")
    assert pq.filter.object_class == "person" and pq.filter.zone == "main_gate"
    assert pq.filter.start == datetime(2026, 11, 30, 22, 0)
    assert all(s.start >= pq.filter.start for s in res)
    assert any("dark hoodie" in s.label for s in res)


def test_alerts_intent(toolkit):
    pq, res = toolkit.search.natural("show critical alerts")
    assert pq.intent == "alerts" and res and all(r["severity"] == "critical" for r in res)


def test_fulltext_fallback_finds_words_the_schema_does_not_model(toolkit):
    pq, res = toolkit.search.natural("plate MH14")
    assert res  # FTS5 over captions


def test_entity_resolution_from_text(toolkit):
    hits = toolkit.search.resolve_entity("blue F150")
    assert len(hits) == 1 and len(hits[0]["visits"]) == 2


def test_nl_time_phrases():
    p = NLQueryParser(__import__("nightwing.perception.text_parser", fromlist=["x"]).CaptionParser(), DAY)
    assert p._time_range("between 8 and 9 am") == (datetime(2026, 11, 30, 8), datetime(2026, 11, 30, 9))
    a, b = p._time_range("between 23:00 and 01:00")
    assert (a, b) == (datetime(2026, 11, 30, 23), datetime(2026, 12, 1, 1))
    assert p._time_range("before 2am")[1] == datetime(2026, 12, 1, 2)   # rolls past midnight
    assert p._time_range("last night")[0] == datetime(2026, 11, 30, 21)


def test_store_roundtrip_and_reassign(tmp_path):
    idx = FrameIndex(tmp_path / "t.db")
    ts = datetime(2026, 11, 30, 12, 0)
    f = Frame(frame_id=1, ts=ts, description="Frame 1: a red car parked at the driveway")
    d = Detection(frame_id=1, ts=ts, object_class="vehicle", color="red", subtype="car", zone="driveway",
                  entity_id="veh-002")
    idx.add_frame(f, None, "driveway", [d])
    idx.flush()
    idx.reassign_entities([("veh-002", "veh-001")])
    assert idx.query("SELECT entity_id FROM detections")[0][0] == "veh-001"
    assert idx.query("SELECT rowid FROM frames_fts WHERE frames_fts MATCH 'cars'")  # porter stemming
