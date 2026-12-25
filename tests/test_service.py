"""The live service end to end: HTTP in, alerts out, and what happens around restarts, auth and webhooks."""

import http.server
import json
import logging
import logging.config
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("fastapi")
import uvicorn.config  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from typer.testing import CliRunner  # noqa: E402

from nightwing.agent.llm import LLMChoice  # noqa: E402
from nightwing.config import ConfigError  # noqa: E402
from nightwing.indexing.store import FrameIndex  # noqa: E402
from nightwing.logs import setup_logging  # noqa: E402
from nightwing.models import Alert, Frame, Severity  # noqa: E402
from nightwing.pipeline.sinks import WebhookSink  # noqa: E402
from nightwing.service import api  # noqa: E402
from nightwing.service.api import create_app  # noqa: E402
from nightwing.service.live import LiveService  # noqa: E402

OFFLINE = LLMChoice("offline", None, None, "test")
T0 = datetime(2026, 11, 30, 10, 0)


def frame(caption: str, seconds: float = 0, base: datetime = T0, **kw) -> dict:
    return {"ts": (base + timedelta(seconds=seconds)).isoformat(), "description": caption, **kw}


@pytest.fixture
def service(tmp_path):
    return LiveService(tmp_path / "live.db", llm=OFFLINE)


@pytest.fixture
def client(service):
    with TestClient(create_app(service)) as c:
        yield c


def post(client, **batch):
    r = client.post("/v1/ingest", json=batch)
    assert r.status_code == 200, r.text
    return r.json()


# ------------------------------------------------------------------- ingest

def test_an_incident_raises_an_alert_that_is_readable_at_once(client):
    out = post(client, frames=[frame("Grey smoke rising at the warehouse.")])
    assert [a["severity"] for a in out["alerts"]] == ["critical"]
    assert [a["message"] for a in client.get("/v1/alerts").json()] == [out["alerts"][0]["message"]]
    found = client.get("/v1/frames/1").json()
    assert found["detections"][0]["label"] == "Grey smoke"
    assert client.get("/v1/frames/999").status_code == 404


def test_the_simulated_day_over_http_matches_the_batch_pipeline(client, day_run, monkeypatch, prop, scenario):
    from nightwing.config import DEFAULT_SCENARIO
    from nightwing.service import replay

    monkeypatch.setattr(replay, "_post", lambda url, body, key: post(client, **body))
    totals = replay.replay_scenario("http://x", DEFAULT_SCENARIO, prop, batch_s=300)
    pipe, _ = day_run
    assert totals["frames"] == pipe.stats.frames
    live = [(a["ts"], a["message"]) for a in reversed(client.get("/v1/alerts").json())]
    assert sorted(live) == sorted((a.ts.strftime("%Y-%m-%d %H:%M:%S"), a.message) for a in pipe.alerts)
    assert "twice (08:01 and 17:30)" in client.get("/v1/summary").json()["text"]


def test_items_in_one_batch_may_arrive_in_any_order(client):
    person = [frame("A person climbing the east fence.", s) for s in (8, 0, 4)]
    post(client, frames=person)
    assert [client.get(f"/v1/frames/{i}").json()["ts"][-2:] for i in (1, 2, 3)] == ["08", "00", "04"]
    assert client.get("/metrics").text.count("nightwing_late_items_total 0")


def test_retrying_a_batch_with_ids_changes_nothing(client):
    batch = [frame("Grey smoke rising at the warehouse.", i * 4, frame_id=10 + i) for i in range(3)]
    first = post(client, frames=batch)
    again = post(client, frames=batch)
    assert first["frames"] == 3 and (again["frames"], again["duplicates"], again["alerts"]) == (0, 3, [])
    assert post(client, frames=[frame("A red car.", 60)])["frames"] == 1
    assert client.get("/v1/frames/13").status_code == 200       # ids we assign continue after the sender's


def test_utc_input_is_judged_in_site_time(client):
    at_night = datetime(2026, 11, 30, 20, 0, tzinfo=timezone.utc)      # 01:30 in Asia/Kolkata
    out = post(client, frames=[frame("A person walking in the driveway.", i * 4, at_night) for i in range(3)])
    assert [a["rule_id"] for a in out["alerts"]] == ["after_hours_person"]
    assert out["alerts"][0]["ts"].startswith("2026-12-01T01:30")


def test_position_can_be_sent_as_lat_lon(client, service, prop):
    lat, lon = prop.to_latlon(12.0, -30.0)
    post(client, telemetry=[{"ts": T0.isoformat(), "lat": lat, "lon": lon, "alt_m": 35, "battery_pct": 80}])
    row = service.index.query("SELECT x_m, y_m FROM telemetry")[0]
    assert (round(row[0], 1), round(row[1], 1)) == (12.0, -30.0)


@pytest.mark.parametrize("batch", [
    {"frames": [{"ts": "2026-11-30T10:00:00"}]},
    {"frames": [{"ts": "yesterday", "description": "x"}]},
    {"frames": [{"ts": "2026-11-30T10:00:00", "descripton": "typo"}]},
    {"frames": [{"ts": "2099-01-01T00:00:00", "description": "a clock gone wrong would trigger retention"}]},
    {"frames": [{"ts": "2026-11-30T10:00:00", "description": "x", "image_path": "/etc/passwd"}]},
    {"telemetry": [{"ts": "2026-11-30T10:00:00", "alt_m": 30, "battery_pct": 50}]},
    {"telemetry": [{"ts": "2026-11-30T10:00:00", "x_m": 0, "y_m": 0, "alt_m": 30, "battery_pct": 400}]},
])
def test_bad_input_is_refused_whole(client, batch):
    assert client.post("/v1/ingest", json=batch).status_code == 422
    assert client.get("/v1/alerts").json() == []


def test_oversized_bodies_are_refused(service, monkeypatch):
    monkeypatch.setattr(api, "MAX_BODY_BYTES", 1000)
    with TestClient(create_app(service)) as c:
        assert c.post("/v1/ingest", content=b"x" * 2000).status_code == 413
        assert c.post("/v1/ingest", content=(b"x" * 300 for _ in range(10))).status_code == 413      # no Content-Length


# --------------------------------------------------------------------- read

def test_alert_filters_and_paging(client):
    post(client, frames=[frame("Grey smoke rising at the warehouse."), frame("A person climbing the east fence.", 60)])
    newest, oldest = client.get("/v1/alerts").json()
    assert newest["ts"] > oldest["ts"]
    assert client.get("/v1/alerts", params={"limit": 1, "offset": 1}).json() == [oldest]
    assert client.get("/v1/alerts", params={"category": "safety"}).json() == []
    assert client.get("/v1/alerts", params={"start": "2026-11-30T10:00:30"}).json() == [newest]
    assert client.get("/v1/alerts", params={"min_severity": "urgent"}).status_code == 422


def test_search_reports_how_it_read_the_query(client):
    post(client, frames=[frame("A red car parked in the driveway.", i * 4) for i in range(3)])
    out = client.get("/v1/search", params={"q": "red car"}).json()
    assert out["intent"] == "sightings" and out["results"][0]["frames"] == 3


def test_follow_up_questions_keep_their_thread(client):
    truck = "A blue Ford F150 pickup truck entering at the main gate."
    post(client, frames=[frame(truck, i * 4) for i in range(3)] + [frame(truck, 18000 + i * 4) for i in range(3)])
    ask = lambda q, t: client.post("/v1/ask", json={"question": q, "thread_id": t}).json()["text"]  # noqa: E731
    assert "2 time(s)" in ask("How many times did the blue F150 enter?", "a")
    assert "15:00" in ask("When was the second time?", "a")


def test_the_analyst_talks_about_the_last_day_and_the_api_about_everything(client):
    post(client, frames=[frame("Grey smoke rising at the warehouse.")])
    post(client, frames=[frame("A red car parked in the driveway.", i * 4, T0 + timedelta(days=3)) for i in range(3)])
    assert len(client.get("/v1/alerts").json()) == 1
    ask = client.post("/v1/ask", json={"question": "Any critical alerts?"}).json()["text"]
    assert "No alerts" in ask
    assert "smoke" not in client.get("/v1/summary").json()["text"]


# --------------------------------------------------------------- operations

def test_only_health_checks_are_open_when_a_key_is_set(service):
    with TestClient(create_app(service, api_key="secret")) as c:
        assert c.get("/healthz").status_code == c.get("/readyz").status_code == 200
        for path in ("/metrics", "/v1/alerts", "/v1/entities", "/v1/frames/1", "/v1/search?q=x", "/v1/summary"):
            assert c.get(path).status_code == 401, path
            assert c.get(path, headers={"Authorization": "Bearer wrong"}).status_code == 401, path
        assert c.post("/v1/ingest", json={}).status_code == c.post("/v1/ask", json={"question": "x"}).status_code == 401
        assert c.get("/v1/alerts", headers={"Authorization": "Bearer secret"}).status_code == 200


def test_metrics_are_prometheus_text(client):
    post(client, frames=[frame("Grey smoke rising at the warehouse.")])
    lines = client.get("/metrics").text.splitlines()
    assert "nightwing_frames_total 1" in lines and "nightwing_alerts_total 1" in lines
    assert all(line.startswith("#") or float(line.split()[1]) >= 0 for line in lines)


def test_a_restarted_service_continues_where_it_stopped(tmp_path):
    db = tmp_path / "live.db"
    with TestClient(create_app(LiveService(db, llm=OFFLINE))) as c:
        post(c, frames=[frame("Grey smoke rising at the warehouse.")])
    with TestClient(create_app(LiveService(db, llm=OFFLINE))) as c:
        post(c, frames=[frame("A person climbing the east fence.", 60)])
        assert {a["alert_id"] for a in c.get("/v1/alerts").json()} == {"ALT-0001", "ALT-0002"}
        assert c.get("/v1/frames/2").status_code == 200


def test_retention_runs_as_time_passes(tmp_path):
    svc = LiveService(tmp_path / "live.db", llm=OFFLINE, retention_days=2)
    with TestClient(create_app(svc)) as c:
        post(c, frames=[frame("Grey smoke rising at the warehouse.")])
        post(c, frames=[frame("A red car parked in the driveway.", base=T0 + timedelta(days=3))])
        assert c.get("/v1/alerts").json() == []
        assert c.get("/v1/frames/1").status_code == 404 and c.get("/v1/frames/2").status_code == 200


def test_recorded_footage_is_never_opened_as_a_live_index(tmp_path):
    index = FrameIndex(tmp_path / "x.db")
    index.add_frame(Frame(frame_id=1, ts=T0, description="x"), None, None, [])
    index.close()
    with pytest.raises(ConfigError, match="recorded footage"):
        LiveService(tmp_path / "x.db", llm=OFFLINE)


def test_two_services_cannot_share_an_index(tmp_path):
    db = tmp_path / "live.db"
    first = LiveService(db, llm=OFFLINE)
    with pytest.raises(ConfigError, match="already using"):
        LiveService(db, llm=OFFLINE)
    first.close()
    LiveService(db, llm=OFFLINE).close()


def test_cli_protects_live_data_and_open_ports(tmp_path, monkeypatch):
    from nightwing.cli import app

    monkeypatch.delenv("NIGHTWING_API_KEY", raising=False)
    monkeypatch.setenv("COLUMNS", "40")      # messages must stay on one line however narrow the terminal is
    LiveService(tmp_path / "live.db", llm=OFFLINE).close()
    erased = CliRunner().invoke(app, ["run", "--db", str(tmp_path / "live.db")])
    assert erased.exit_code == 1 and f"{tmp_path / 'live.db'} is a live index" in erased.output
    exposed = CliRunner().invoke(app, ["serve", "--host", "0.0.0.0", "--db", str(tmp_path / "y.db")])
    assert exposed.exit_code == 1 and "NIGHTWING_API_KEY" in exposed.output
    assert CliRunner().invoke(app, ["check-config"]).exit_code == 0


# ------------------------------------------------------------------ webhook

@pytest.fixture
def receiver():
    """A local HTTP server that answers with the queued status codes, then 200."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.got.append(body)
            self.send_response(self.server.replies.pop(0) if self.server.replies else 200)
            self.end_headers()

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.got, srv.replies = [], []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()


def alert(n: int, severity: Severity = Severity.HIGH) -> Alert:
    return Alert(alert_id=f"ALT-{n:04d}", rule_id="r", ts=T0, severity=severity, category="security", title="t", message="m")


def sink_for(srv, **kw) -> WebhookSink:
    return WebhookSink(f"http://127.0.0.1:{srv.server_address[1]}/hook", backoff_s=0.01, **kw)


def test_webhook_filters_by_severity_and_retries_until_delivered(receiver):
    receiver.replies = [503, 429]
    sink = sink_for(receiver)
    sink.alerts([alert(1), alert(2, Severity.LOW)])
    sink.close()
    assert [b["alert_id"] for b in receiver.got] == ["ALT-0001"] * 3
    assert receiver.got[0]["text"] == "[HIGH] m"
    assert (sink.sent, sink.failures) == (1, 0)


def test_webhook_does_not_retry_a_rejected_request(receiver):
    receiver.replies = [400]
    sink = sink_for(receiver)
    sink.alerts([alert(1)])
    sink.close()
    assert len(receiver.got) == 1 and (sink.sent, sink.failures) == (0, 1)


def test_a_dead_webhook_never_slows_the_alert_path():
    sink = WebhookSink("http://127.0.0.1:9/nothing-listens-here", backoff_s=0.01, max_attempts=2)
    t0 = time.perf_counter()
    sink.alerts([alert(i) for i in range(50)])
    assert time.perf_counter() - t0 < 0.1
    sink.close()
    assert sink.failures == 50


def test_webhook_url_must_be_http():
    with pytest.raises(ConfigError):
        WebhookSink("file:///etc/passwd")


def test_json_logging_covers_the_web_server_too(monkeypatch, capsys):
    loggers = [logging.getLogger(name) for name in ("nightwing", "uvicorn", "uvicorn.error", "uvicorn.access")]
    before = [(log.handlers[:], log.level, log.propagate) for log in loggers]
    monkeypatch.setenv("NIGHTWING_LOG_FORMAT", "json")
    try:
        logging.config.dictConfig(uvicorn.config.LOGGING_CONFIG)      # what uvicorn does when left to itself
        setup_logging("INFO")
        logging.getLogger("nightwing.service.live").info("ready")
        logging.getLogger("uvicorn.access").info('%s - "%s %s HTTP/%s" %d', "127.0.0.1:1", "GET", "/readyz", "1.1", 200)
        lines = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
        assert [line["message"] for line in lines] == ["ready", '127.0.0.1:1 - "GET /readyz HTTP/1.1" 200']
    finally:
        for log, (handlers, level, propagate) in zip(loggers, before, strict=True):
            log.handlers[:], log.propagate = handlers, propagate
            log.setLevel(level)
