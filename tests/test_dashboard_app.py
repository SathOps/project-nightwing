"""Smoke tests for the Streamlit dashboard: every tab renders against a real index without an exception."""

import sys
from pathlib import Path

import pytest

from nightwing.indexing.store import FrameIndex
from nightwing.perception.perceiver import Perceiver
from nightwing.pipeline.runner import Pipeline
from nightwing.simulation.simulator import Simulator

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = str(Path(__file__).resolve().parents[1] / "src" / "nightwing" / "dashboard" / "app.py")


@pytest.fixture(scope="module")
def day_db(tmp_path_factory, prop, parser, scenario) -> str:
    path = tmp_path_factory.mktemp("dash") / "day.db"
    index = FrameIndex(str(path))
    index.set_meta("day_start", scenario.start.isoformat())
    Pipeline(prop, index, perceiver=Perceiver(parser)).run(Simulator(scenario, prop).stream())
    index.close()
    return str(path)


@pytest.fixture
def app(day_db, monkeypatch):
    monkeypatch.setenv("NIGHTWING_LLM", "offline")   # no model server needed
    monkeypatch.setattr(sys, "argv", ["app.py", "--db", day_db])
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    return at


def test_every_tab_renders(app, monkeypatch):
    assert not app.exception, [e.value for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    assert [t.label.split(" ", 1)[1] for t in app.tabs] == [
        "Overview", "3D replay", "Search", "Analyst", "Real video", "Flight safety"]
    # "Search frames" (CLIP search over real video) once crashed: its form key collided with the stored query
    import nightwing.indexing.semantic as semantic

    monkeypatch.setattr(semantic.SemanticIndex, "search", lambda self, q, k=6: [])  # no CLIP download in tests
    for button in [b for b in app.button if b.label == "Search frames"]:  # absent without data/video.db
        button.click().run()
        assert not app.exception, [e.value for e in app.exception]


@pytest.mark.parametrize("query", ["show all truck events", "critical alerts", "plate MH14", "zzzz no match"])
def test_search_handles_every_intent_and_no_results(app, query):
    app.text_input(key="nw_q").set_value(query).run()
    assert not app.exception, [e.value for e in app.exception]


def test_analyst_answers_offline_and_keeps_history(app):
    app.chat_input[0].set_value("How many times did the blue Ford F150 enter?").run()
    assert not app.exception, [e.value for e in app.exception]
    assert len(app.chat_message) == 2
    assert "08:01" in app.chat_message[1].markdown[0].value


def test_bad_index_path_shows_an_error_not_a_crash(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["app.py", "--db", str(tmp_path / "missing.db")])
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    assert at.error and "nightwing run" in at.error[0].value



def test_a_live_index_with_a_few_minutes_of_footage_renders(monkeypatch, tmp_path):
    """Less than an hour of data once crashed the replay tab: a slider cannot span a single value."""
    from datetime import datetime, timedelta

    from nightwing.agent.llm import LLMChoice
    from nightwing.models import Frame
    from nightwing.service.live import LiveService

    svc = LiveService(tmp_path / "live.db", llm=LLMChoice("offline", None, None, "test"))
    svc.ingest([], [(None, Frame(frame_id=0, ts=datetime(2026, 11, 30, 10) + timedelta(seconds=4 * i),
                                 description="Grey smoke rising at the warehouse.")) for i in range(5)])
    monkeypatch.setenv("NIGHTWING_LLM", "offline")
    monkeypatch.setattr(sys, "argv", ["app.py", "--db", str(tmp_path / "live.db")])
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_the_page_loads_nothing_from_other_hosts():
    source = Path(APP).read_text()
    assert "http://" not in source and "https://" not in source
