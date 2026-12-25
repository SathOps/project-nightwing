"""Vision-language backends that turn a real frame into a caption (+ objects).

Three interchangeable backends, chosen with `make_vlm(name)`:

    blip     Salesforce BLIP-base captioner, plus CLIP zero-shot tags. Runs on-device
             (Apple MPS / CUDA / CPU), ~0.2 s per frame on an M-series Mac. Captions are
             short and generic ("a car parked in a parking lot") but fast and private.
    ollama   qwen2.5-VL 3B served locally by Ollama, prompted for a security caption and
             a JSON object list. Much richer descriptions, ~3-6 s per frame on a laptop.
    gemini   Gemini Flash over the API (needs GOOGLE_API_KEY). Best quality, fastest
             per frame, but frames leave the site and free-tier rate limits apply.

All return a `VLMResult` with the same shape, so the rest of the pipeline does
not care which one produced it. CLIP is also used for embeddings, which power
text-to-image search over indexed frames.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Protocol

import cv2
import numpy as np

from ..agent.llm import DEFAULT_ANTHROPIC_MODEL, DEFAULT_GEMINI_MODEL, DEFAULT_OLLAMA_VLM, ollama_models, ollama_url
from ..config import ConfigError

VLM_TIMEOUT_S = 180.0

SECURITY_PROMPT = """You are the camera analyst on a security patrol drone looking down at a property.
Describe this aerial frame for the security log.

Reply with JSON only, in this form:
{"caption": "<one concrete sentence: what is visible, colours, where in the scene, what it is doing>",
 "objects": [<one entry per kind of object you can clearly see>]}

Each object entry has these keys:
  class       one of: vehicle, person, animal, package, hazard
  subtype     e.g. car, pickup truck, suv, van, truck, bus, train, motorcycle, bicycle, dog
  color       main colour, or null
  action      e.g. parked, moving, walking, standing
  location    where in the scene, e.g. driveway, street, parking lot, platform
  count       how many of them you can see (an integer, at least 1)
  confidence  0.0-1.0

Example of one entry: {"class": "vehicle", "subtype": "car", "color": "red", "action": "parked", "location": "driveway", "count": 2, "confidence": 0.8}

Rules: list only objects you can actually see in this frame. If you see no vehicles, people, animals, packages
or hazards, return "objects": []. The caption and the list must agree. No text outside the JSON."""
PROMPT_VERSION = 2

CLIP_LABELS = [
    "a parked car", "a moving car on a road", "a pickup truck", "a van", "a bus", "a train", "a person walking",
    "a group of people", "a bicycle", "a dog", "houses and gardens", "a parking lot", "an empty road",
    "trees and grass", "a railway platform", "smoke or fire", "a fence", "a swimming pool", "a construction site",
]


@dataclass
class VLMResult:
    caption: str
    objects: list[dict[str, Any]] = field(default_factory=list)
    tags: list[tuple[str, float]] = field(default_factory=list)
    model: str = ""
    latency_s: float = 0.0
    raw: str = ""


class VLM(Protocol):
    name: str

    def describe(self, image_bgr: np.ndarray) -> VLMResult: ...


# --------------------------------------------------------------------- helpers

def _device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def to_jpeg_b64(image_bgr: np.ndarray, max_side: int = 768, quality: int = 85) -> str:
    h, w = image_bgr.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        image_bgr = cv2.resize(image_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return base64.b64encode(buf.tobytes()).decode()


def parse_vlm_json(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Lenient JSON extraction: handles code fences, prose around the JSON and bare captions."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S)
    m = re.search(r"\{.*\}", t, flags=re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            caption = str(data.get("caption") or data.get("description") or "").strip()
            objs = data.get("objects") or data.get("detections") or []
            objs = [o for o in objs if isinstance(o, dict)]
            return caption, objs
        except json.JSONDecodeError:
            pass
    # Truncated or malformed JSON: salvage the caption field if it is there.
    cap = re.search(r'"(?:caption|description)"\s*:\s*"((?:[^"\\]|\\.)+)', t)
    if cap:
        return cap.group(1).strip(), []
    first = t.split("\n")[0][:300].strip()
    if not re.search(r"[A-Za-z]{3}", first):     # e.g. "{" - nothing usable
        return "", []
    return first, []


# --------------------------------------------------------------------- CLIP

class ClipModel:
    """CLIP ViT-B/32 for zero-shot tags and image/text embeddings (512-d, L2-normalised)."""

    name = "openai/clip-vit-base-patch32"

    def __init__(self) -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = _device()
        self.model = CLIPModel.from_pretrained(self.name).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(self.name)
        self._label_emb = self.embed_texts([f"an aerial drone photo of {lbl}" for lbl in CLIP_LABELS])

    def _feat(self, out):
        # transformers versions differ: some return a tensor, some a model output
        t = out if hasattr(out, "norm") else getattr(out, "pooler_output", out[0])
        return t / t.norm(dim=-1, keepdim=True)

    def embed_images(self, images_bgr: list[np.ndarray]) -> np.ndarray:
        rgb = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in images_bgr]
        with self.torch.no_grad():
            inputs = self.proc(images=rgb, return_tensors="pt").to(self.device)
            feats = self._feat(self.model.get_image_features(**inputs))
        return feats.float().cpu().numpy()

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        with self.torch.no_grad():
            inputs = self.proc(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
            feats = self._feat(self.model.get_text_features(**inputs))
        return feats.float().cpu().numpy()

    def tags(self, image_bgr: np.ndarray, top_k: int = 4, emb: np.ndarray | None = None) -> list[tuple[str, float]]:
        e = emb if emb is not None else self.embed_images([image_bgr])[0]
        logits = 100.0 * self._label_emb @ e
        p = np.exp(logits - logits.max())
        p /= p.sum()
        order = np.argsort(-p)[:top_k]
        return [(CLIP_LABELS[i], round(float(p[i]), 3)) for i in order]


@lru_cache(maxsize=1)
def clip_model() -> ClipModel:
    return ClipModel()


# --------------------------------------------------------------------- BLIP

class BlipVLM:
    name = "blip"
    model_id = "Salesforce/blip-image-captioning-base"

    def __init__(self, with_clip: bool = True) -> None:
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor

        self.torch = torch
        self.device = _device()
        self.proc = BlipProcessor.from_pretrained(self.model_id)
        self.model = BlipForConditionalGeneration.from_pretrained(self.model_id).to(self.device).eval()
        self.clip = clip_model() if with_clip else None

    def describe(self, image_bgr: np.ndarray) -> VLMResult:
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        with self.torch.no_grad():
            inputs = self.proc(images=rgb, text="an aerial view of", return_tensors="pt").to(self.device)
            out = self.model.generate(**inputs, max_new_tokens=40, num_beams=3, repetition_penalty=1.3)
        caption = self.proc.decode(out[0], skip_special_tokens=True).strip()
        tags = self.clip.tags(image_bgr) if self.clip else []
        return VLMResult(caption=caption[:1].upper() + caption[1:], tags=tags, model=self.model_id,
                         latency_s=time.perf_counter() - t0)


# --------------------------------------------------------------- chat-model VLMs

class ChatVLM:
    """Any LangChain chat model that accepts images (Ollama qwen2.5-VL, Gemini, Claude)."""

    def __init__(self, name: str, chat, model_id: str):
        self.name, self.chat, self.model_id = name, chat, model_id

    def describe(self, image_bgr: np.ndarray) -> VLMResult:
        from langchain_core.messages import HumanMessage

        t0 = time.perf_counter()
        b64 = to_jpeg_b64(image_bgr)
        msg = HumanMessage(content=[
            {"type": "text", "text": SECURITY_PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ])
        resp = self.chat.invoke([msg])
        raw = resp.content if isinstance(resp.content, str) else json.dumps(resp.content)
        caption, objs = parse_vlm_json(raw)
        return VLMResult(caption=caption, objects=objs, model=self.model_id, latency_s=time.perf_counter() - t0, raw=raw)


def make_vlm(name: str | None = None) -> VLM:
    name = (name or os.environ.get("NIGHTWING_VLM") or "ollama").lower()
    if name == "blip":
        return BlipVLM()
    if name == "ollama":
        from langchain_ollama import ChatOllama

        model = os.environ.get("NIGHTWING_VLM_MODEL") or DEFAULT_OLLAMA_VLM
        available = ollama_models()
        if not available:
            raise ConfigError(f"Ollama is not running at {ollama_url()} (start it, or use --vlm blip)")
        if model not in available and f"{model}:latest" not in available:
            raise ConfigError(f"Ollama model '{model}' is not pulled (run: ollama pull {model})")
        chat = ChatOllama(model=model, temperature=0, format="json", num_ctx=4096, keep_alive="15m",
                          base_url=ollama_url(), client_kwargs={"timeout": VLM_TIMEOUT_S})
        return ChatVLM("ollama", chat, model)
    if name in ("gemini", "google"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ConfigError("GOOGLE_API_KEY is not set")
        model = os.environ.get("NIGHTWING_VLM_MODEL") or DEFAULT_GEMINI_MODEL
        chat = ChatGoogleGenerativeAI(model=model, google_api_key=key, temperature=0, max_retries=4,
                                      timeout=VLM_TIMEOUT_S)
        return ChatVLM("gemini", chat, model)
    if name == "anthropic":
        from langchain_anthropic import ChatAnthropic

        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise ConfigError("ANTHROPIC_API_KEY is not set")
        model = os.environ.get("NIGHTWING_VLM_MODEL") or DEFAULT_ANTHROPIC_MODEL
        return ChatVLM("anthropic", ChatAnthropic(model=model, max_tokens=1024, timeout=VLM_TIMEOUT_S), model)
    raise ConfigError(f"unknown VLM backend: {name} (expected ollama, blip, gemini or anthropic)")
