"""Optional checks against real models. Skipped unless weights / an Ollama server are available."""

import cv2
import pytest

from nightwing.agent.llm import ollama_models

pytestmark = pytest.mark.models


def _frame():
    path = "data/videos/oak_park_residential.webm"
    cap = cv2.VideoCapture(path)
    ok, img = cap.read()
    cap.release()
    if not ok:
        pytest.skip("sample video not downloaded")
    return img


def test_blip_caption_is_aerial_and_meaningful():
    pytest.importorskip("transformers")
    from nightwing.perception.vlm import BlipVLM

    try:
        vlm = BlipVLM()
    except OSError:
        pytest.skip("BLIP weights not available offline")
    r = vlm.describe(_frame())
    assert "aerial" in r.caption.lower() and len(r.tags) == 4


@pytest.mark.skipif("qwen2.5vl:3b" not in ollama_models(), reason="Ollama qwen2.5vl:3b not available")
def test_ollama_vlm_returns_structured_objects():
    from nightwing.perception.vlm import make_vlm

    r = make_vlm("ollama").describe(_frame())
    assert r.caption and isinstance(r.objects, list)
