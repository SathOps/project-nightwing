"""Failure modes that matter once the system runs unattended: reused indexes, bad input, bad config, retention."""

import os
import random
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import pytest
import yaml

from nightwing.agent.llm import DEFAULT_GEMINI_MODEL, make_chat_model, ollama_url
from nightwing.config import ConfigError, property_path
from nightwing.indexing.store import FrameIndex
from nightwing.models import FlightMode, Frame, Severity, Telemetry
from nightwing.perception.perceiver import Perceiver
from nightwing.pipeline.runner import Pipeline
from nightwing.rules.engine import Rule, RuleEngine, load_rules, rule_problems
from nightwing.site import PropertyMap

T0 = datetime(2026, 11, 30, 10, 0)


def frames(caption: str, start: datetime = T0, first_id: int = 1, n: int = 3) -> list[Frame]:
    return [Frame(frame_id=first_id + i, ts=start + timedelta(seconds=4 * i), description=caption) for i in range(n)]


def run(prop, index, items) -> Pipeline:
    pipe = Pipeline(prop, index)
    pipe.run(items)
    return pipe


# ------------------------------------------------------- several runs, one index

def test_a_second_run_never_overwrites_earlier_alerts_or_entities(prop, tmp_path):
    db = tmp_path / "x.db"
    run(prop, FrameIndex(db), frames("Grey smoke rising at the warehouse.") + frames("A red car parked in the driveway.", first_id=10))
    index = FrameIndex(db)
    run(prop, index, frames("A person climbing the east fence.", T0 + timedelta(hours=1), 100)
        + frames("A blue van parked in the driveway.", T0 + timedelta(hours=1), 110))
    messages = [r[0] for r in index.query("SELECT message FROM alerts ORDER BY alert_id")]
    assert any("smoke" in m for m in messages) and any("climbing" in m for m in messages)
    labels = {r[0] for r in index.query("SELECT label FROM entities WHERE object_class='vehicle'")}
    assert labels == {"Red car", "Blue van"}


def test_restart_keeps_identity_visits_and_duplicate_detection(prop, tmp_path):
    db = tmp_path / "x.db"
    truck = "A blue Ford F150 pickup truck entering at the main gate."
    run(prop, FrameIndex(db), frames(truck))
    index = FrameIndex(db)
    pipe = Pipeline(prop, index)
    assert pipe.resume() == 1
    pipe.run(frames(truck) + frames(truck, T0 + timedelta(hours=5), 50))     # a retry of old frames, then a new visit
    assert pipe.stats.duplicates == 3
    rows = index.query("SELECT entity_id, n_visits FROM entities")
    assert [tuple(r) for r in rows] == [("veh-001", 2)]
    assert index.query("SELECT COUNT(*) FROM alerts WHERE rule_id='repeat_vehicle'")[0][0] == 1


def test_an_index_from_a_newer_version_is_refused(tmp_path):
    db = tmp_path / "x.db"
    FrameIndex(db).close()
    with sqlite3.connect(db) as con:
        con.execute("PRAGMA user_version = 99")
    with pytest.raises(ValueError, match="newer"):
        FrameIndex(db)


def test_failed_flush_keeps_the_data_and_the_next_one_writes_it_once(prop):
    index = FrameIndex(":memory:")
    index.conn.execute("ALTER TABLE events RENAME TO events_gone")
    pipe = Pipeline(prop, index)
    for f in frames("A red car parked in the driveway."):
        pipe.process(f)
    with pytest.raises(sqlite3.OperationalError):
        index.flush()
    assert index.count("frames") == 0                 # nothing half-written
    index.conn.execute("ALTER TABLE events_gone RENAME TO events")
    index.flush()
    assert index.count("frames") == 3 and index.count("detections") == 3


# --------------------------------------------------------------------- retention

def test_retention_removes_old_rows_everywhere_and_search_stays_consistent(prop):
    index = FrameIndex(":memory:")
    pipe = Pipeline(prop, index)
    late = T0 + timedelta(days=10)
    for f in frames("Grey smoke rising at the warehouse.") + frames("A red car parked in the driveway.", late, 100):
        pipe.process(f)
    removed = pipe.forget(T0 + timedelta(days=5))
    assert removed["frames"] == 3 and removed["alerts"] == 1 and removed["entities"] == 1
    assert index.count("frames") == 3 and index.count("alerts") == 0
    assert set(pipe.tracker.entities) == {"veh-001"}
    hits = "SELECT rowid FROM frames_fts WHERE frames_fts MATCH ?"
    assert index.query(hits, ("smoke",)) == [] and len(index.query(hits, ("car",))) == 3
    index.conn.execute("INSERT INTO frames_fts(frames_fts, rank) VALUES('integrity-check', 1)")


# ----------------------------------------------------------- untrusted model output

@pytest.mark.parametrize("junk", [
    {"count": "several"}, {"count": float("inf")}, {"plate": 1234}, {"model": ["F150"]}, {"descriptors": 5},
    {"descriptors": {"a": 1}}, {"confidence": float("nan")}, {"confidence": "high"}, {"color": ["red"]}, {"location": {"x": 1}},
])
def test_malformed_vlm_fields_do_not_lose_the_object(parser, junk):
    dets = Perceiver(parser)(Frame(frame_id=1, ts=T0, description="x", vlm_objects=[{"class": "car", **junk}]))
    assert len(dets) == 1 and dets[0].count == 1 and 0 <= dets[0].confidence <= 1


def test_random_vlm_objects_never_break_the_pipeline(prop):
    rng = random.Random(1)
    values = [None, "", "red", "car", "person", 0, -3, 2.5, "NaN", [], ["a", 1], {"k": "v"}, True, "no|yes", "🚗" * 50]
    keys = ["class", "type", "subtype", "color", "make", "model", "plate", "action", "location", "count", "confidence", "descriptors"]
    items = [Frame(frame_id=i, ts=T0 + timedelta(seconds=i), description=rng.choice(["x", "No vehicles visible.", "{"]),
                   vlm_objects=[{k: rng.choice(values) for k in rng.sample(keys, 6)} for _ in range(3)]) for i in range(1, 400)]
    index = FrameIndex(":memory:")
    pipe = run(prop, index, items)
    assert index.count("frames") == 399 and pipe.stats.unreadable == 0


def test_a_perceiver_crash_still_indexes_the_frame(prop):
    def broken(frame):
        raise RuntimeError("boom")

    index = FrameIndex(":memory:")
    pipe = Pipeline(prop, index, perceiver=broken)
    pipe.run(frames("A red car."))
    assert index.count("frames") == 3 and pipe.stats.unreadable == 3


def test_a_failing_sink_does_not_silence_the_others(prop):
    class Broken:
        def events(self, events): raise OSError("disk full")
        def alerts(self, alerts): raise OSError("disk full")
        def close(self): pass

    class Keep(Broken):
        got: list = []
        def events(self, events): pass
        def alerts(self, alerts): self.got.extend(alerts)

    keep = Keep()
    Pipeline(prop, sinks=[Broken(), keep]).run(frames("Grey smoke rising at the warehouse."))
    assert len(keep.got) == 1


# --------------------------------------------------------------------------- time

def test_utc_timestamps_are_converted_to_site_time(prop):
    assert prop.timezone == "Asia/Kolkata"
    utc = datetime(2026, 11, 30, 20, 0, tzinfo=timezone.utc)
    assert prop.to_local_time(utc) == datetime(2026, 12, 1, 1, 30)
    assert prop.is_quiet(prop.to_local_time(utc))
    assert prop.to_local_time(T0) is T0


# ------------------------------------------------------------------ configuration

def rule(**kw) -> Rule:
    base = {"id": "r", "type": "presence", "category": "security", "title": "t", "severity": Severity.HIGH, "message": "m"}
    params = {k: v for k, v in kw.items() if k not in base}
    return Rule(**{**base, **{k: v for k, v in kw.items() if k in base}}, params=params)


def test_shipped_rules_are_valid(prop):
    assert rule_problems(load_rules(), prop) == []


@pytest.mark.parametrize(("bad", "expected"), [
    (rule(type="prescence"), "unknown type"),
    (rule(min_sighting=2), "unknown setting 'min_sighting'"),
    (rule(zones=["gate"]), "not on the site map"),
    (rule(zone_kinds=["fence"]), "unknown zone kind"),
    (rule(object_class="persn"), "unknown object_class"),
    (rule(when="night"), "not supported"),
    (rule(type="action"), "needs a list of actions"),
    (rule(message="{dwell_min} min"), "do not provide"),
    (rule(message="{label:.0f}"), "not a valid template"),
    (rule(type="telemetry", category="safety", field="battery", limit=20), "unknown telemetry field"),
    (rule(type="telemetry", category="safety", field="battery_pct", limit="min_bat"), "neither a number nor a flight limit"),
])
def test_a_rule_that_could_never_fire_is_rejected(prop, bad, expected):
    with pytest.raises(ConfigError, match=expected):
        RuleEngine(prop, [bad])


@pytest.mark.parametrize(("change", "expected"), [
    ({"origin": {"lat": 200, "lon": 0}}, "not a valid latitude"),
    ({"zones": {}}, "at least one zone"),
    ({"geofence": [[0, 0], [1, 1]]}, "at least 3 points"),
    ({"timezone": "Mars/Base"}, "IANA"),
    ({"quiet_hours": {"start": 79200}}, "quoted"),
    ({"flight_limits": {"max_alt": 60}}, "not a known limit"),
    ({"allowlist": [{"label": "x", "match": {"colour": "red"}}]}, "not an attribute"),
])
def test_site_mistakes_are_named(change, expected):
    data = yaml.safe_load(property_path().read_text())
    with pytest.raises(ConfigError, match=expected):
        PropertyMap.from_dict({**data, **change})


def test_missing_config_file_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setenv("NIGHTWING_CONFIG_DIR", str(tmp_path))
    with pytest.raises(ConfigError, match="cannot read"):
        PropertyMap.load()
    with pytest.raises(ConfigError, match="cannot read"):
        load_rules()


def test_telemetry_rules_ignore_a_docked_drone(prop):
    eng = RuleEngine(prop)
    docked = [Telemetry(ts=T0 + timedelta(seconds=i), mode=FlightMode.DOCKED, battery_pct=5) for i in range(10)]
    assert [a for t in docked for a in eng.on_telemetry(t)] == []


# ----------------------------------------------------------------- model selection

@pytest.mark.parametrize(("value", "url"), [
    ("", "http://localhost:11434"), ("0.0.0.0:11434", "http://localhost:11434"), ("ollama:11434", "http://ollama:11434"),
    ("gpu-box", "http://gpu-box:11434"), ("http://ollama:11434/", "http://ollama:11434"), ("https://o.example.com", "https://o.example.com"),
])
def test_ollama_host_accepts_every_form_ollama_itself_does(monkeypatch, value, url):
    monkeypatch.setenv("OLLAMA_HOST", value)
    assert ollama_url() == url


def test_a_model_name_only_applies_to_the_provider_it_was_set_for(monkeypatch):
    pytest.importorskip("langchain_google_genai")
    monkeypatch.setenv("NIGHTWING_LLM", "ollama")
    monkeypatch.setenv("NIGHTWING_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("GOOGLE_API_KEY", "test")
    assert make_chat_model("gemini").model == DEFAULT_GEMINI_MODEL


def test_a_missing_key_means_offline_not_a_broken_model(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    choice = make_chat_model("anthropic")
    assert choice.chat is None and "ANTHROPIC_API_KEY" in choice.reason


def test_the_same_footage_gives_the_same_alerts_in_every_process():
    """Python randomises set order per process; two equally good matches must not be decided by it."""
    code = ("from nightwing.config import DEFAULT_SCENARIO\n"
            "from nightwing.evaluation import run_evaluation\n"
            "print(run_evaluation(DEFAULT_SCENARIO, seeds=5, noise=2)['aggregate'])")
    runs = [subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True,
                             env={**os.environ, "PYTHONHASHSEED": seed}) for seed in ("0", "1", "3")]
    outputs = {p.communicate(timeout=120)[0] for p in runs}
    assert all(p.returncode == 0 for p in runs)
    assert len(outputs) == 1


def test_data_can_live_elsewhere_without_copying_the_config(tmp_path):
    (tmp_path / "config").mkdir()            # an unrelated directory that happens to be called config
    out = subprocess.run([sys.executable, "-m", "nightwing.cli", "check-config"], capture_output=True, text=True, timeout=60,
                         cwd=tmp_path, env={**os.environ, "NIGHTWING_HOME": str(tmp_path), "NIGHTWING_CONFIG_DIR": ""})
    assert out.returncode == 0, out.stdout + out.stderr
    assert "zones" in out.stdout
