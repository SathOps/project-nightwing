"""Scalability: throughput holds and the agent's context stays bounded as footage grows."""

import pytest

from nightwing.agent.memory import approx_tokens
from nightwing.agent.toolkit import AnalystToolkit
from nightwing.benchmark import synthetic_stream
from nightwing.indexing.store import FrameIndex
from nightwing.pipeline.runner import Pipeline


@pytest.mark.slow
def test_thirty_thousand_frames(prop, tmp_path):
    idx = FrameIndex(tmp_path / "s.db", batch_size=2000)
    pipe = Pipeline(prop, idx)
    stats = pipe.run(synthetic_stream(30_000, prop))
    assert stats.summary()["throughput_fps"] > 1500
    tk = AnalystToolkit(idx, prop)
    assert approx_tokens(tk.situation_brief(1200)) <= 1200
    assert "sighting" in tk.search_footage("show all truck events")
