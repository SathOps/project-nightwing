"""Shared fixtures. The full 24 h scenario runs once per test session (~0.5 s)."""

from __future__ import annotations

from datetime import datetime

import pytest

from nightwing.agent.toolkit import AnalystToolkit
from nightwing.config import DEFAULT_SCENARIO
from nightwing.evaluation import FrameRecorder
from nightwing.indexing.store import FrameIndex
from nightwing.perception.perceiver import Perceiver
from nightwing.perception.text_parser import CaptionParser
from nightwing.pipeline.runner import Pipeline
from nightwing.simulation.scenario import Scenario
from nightwing.simulation.simulator import Simulator
from nightwing.site import PropertyMap


@pytest.fixture(scope="session")
def prop() -> PropertyMap:
    return PropertyMap.load()


@pytest.fixture(scope="session")
def parser(prop) -> CaptionParser:
    return CaptionParser.for_property(prop)


@pytest.fixture(scope="session")
def scenario() -> Scenario:
    return Scenario.load(DEFAULT_SCENARIO)


@pytest.fixture(scope="session")
def day_run(prop, parser, scenario):
    """(pipeline, recorder) after processing the whole simulated day."""
    rec = FrameRecorder()
    index = FrameIndex(":memory:")
    index.set_meta("day_start", scenario.start.isoformat())
    pipe = Pipeline(prop, index, perceiver=rec.wrap(Perceiver(parser)))
    pipe.run(Simulator(scenario, prop).stream())
    return pipe, rec


@pytest.fixture(scope="session")
def toolkit(day_run, prop) -> AnalystToolkit:
    pipe, _ = day_run
    return AnalystToolkit(pipe.index, prop)


def at(hhmm: str, day: int = 30) -> datetime:
    """Helper: '23:58' -> datetime on 2026-11-<day>."""
    h, m = (int(x) for x in hhmm.split(":")[:2])
    return datetime(2026, 11 if day == 30 else 12, day if day == 30 else 1, h, m)
