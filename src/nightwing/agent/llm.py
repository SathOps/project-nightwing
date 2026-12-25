"""Chat model selection.

The analyst is provider-agnostic (it only needs a LangChain chat model that
supports tool calling). The default is a local model served by Ollama: the
dock's footage never leaves the site and it costs nothing to run. A hosted
model can be swapped in with one environment variable.

    NIGHTWING_LLM=ollama      (default)  NIGHTWING_MODEL=qwen2.5:7b
    NIGHTWING_LLM=gemini                 NIGHTWING_MODEL=gemini-3.5-flash  needs GOOGLE_API_KEY (free tier works)
    NIGHTWING_LLM=anthropic              NIGHTWING_MODEL=claude-opus-5-6   needs ANTHROPIC_API_KEY
    NIGHTWING_LLM=<provider>             any provider supported by langchain's init_chat_model
    NIGHTWING_LLM=offline                no LLM; the rule-based analyst answers instead
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel

DEFAULT_OLLAMA_MODEL = "qwen2.5:7b"
DEFAULT_OLLAMA_VLM = "qwen2.5vl:3b"
DEFAULT_ANTHROPIC_MODEL = "claude-opus-5-6"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"
REQUEST_TIMEOUT_S = 120.0      # a hung model must not hang the caller; the offline analyst answers instead

log = logging.getLogger(__name__)


@dataclass
class LLMChoice:
    provider: str
    model: str | None
    chat: BaseChatModel | None
    reason: str


def ollama_url() -> str:
    """OLLAMA_HOST as a client URL.

    Read on every call because .env is loaded after this module is imported. Ollama's own server uses
    the same variable for its bind address, so "0.0.0.0", "host:port" and "host" all have to work.
    """
    raw = (os.environ.get("OLLAMA_HOST") or "http://localhost:11434").strip().rstrip("/")
    scheme, sep, host = raw.rpartition("://")
    scheme = scheme if sep else "http"
    if ":" not in host:
        host += ":11434" if scheme == "http" else ""
    return f"{scheme}://{host.replace('0.0.0.0', 'localhost', 1)}"


def ollama_models(timeout: float = 1.5) -> list[str]:
    try:
        with urllib.request.urlopen(f"{ollama_url()}/api/tags", timeout=timeout) as r:  # noqa: S310 - operator-configured
            return [m["name"] for m in json.load(r).get("models", [])]
    except (OSError, ValueError):
        return []


def _not_installed(extra: str) -> LLMChoice:
    reason = f"the {extra} package is not installed (run: pip install 'nightwing[{extra}]')"
    log.warning("falling back to the offline analyst: %s", reason)
    return LLMChoice("offline", None, None, reason)


def make_chat_model(provider: str | None = None, model: str | None = None) -> LLMChoice:
    configured = (os.environ.get("NIGHTWING_LLM") or "auto").lower()
    provider = (provider or configured).lower()
    # NIGHTWING_MODEL names a model of the configured provider; it means nothing to a different one
    if model is None and provider == configured:
        model = os.environ.get("NIGHTWING_MODEL") or None

    if provider == "offline":
        return LLMChoice("offline", None, None, "offline mode requested")

    if provider == "auto":
        if os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"):
            provider = "gemini"
        elif os.environ.get("ANTHROPIC_API_KEY"):
            provider = "anthropic"
        elif ollama_models():
            provider = "ollama"
        else:
            return LLMChoice("offline", None, None, "no API key set and no Ollama server found")

    if provider == "ollama":
        available = ollama_models()
        name = model or DEFAULT_OLLAMA_MODEL
        if not available:
            return LLMChoice("offline", None, None, f"Ollama is not running at {ollama_url()}")
        if name not in available and f"{name}:latest" not in available:
            return LLMChoice("offline", None, None, f"Ollama model '{name}' not pulled (run: ollama pull {name})")
        from langchain_ollama import ChatOllama

        chat = ChatOllama(model=name, temperature=0, num_ctx=8192, base_url=ollama_url(),
                          keep_alive="30m",  # stay loaded between questions
                          client_kwargs={"timeout": REQUEST_TIMEOUT_S})
        return LLMChoice("ollama", name, chat, "local model via Ollama")

    if provider in ("gemini", "google", "google_genai"):
        key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not key:
            return LLMChoice("offline", None, None, "gemini needs GOOGLE_API_KEY, which is not set")
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError:
            return _not_installed("gemini")

        name = model or DEFAULT_GEMINI_MODEL
        # max_retries rides out the free tier's per-minute rate limit instead of failing the question
        chat = ChatGoogleGenerativeAI(model=name, google_api_key=key, temperature=0, max_retries=4,
                                      timeout=REQUEST_TIMEOUT_S)
        return LLMChoice("gemini", name, chat, "Google Gemini API")

    if provider == "anthropic":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            return LLMChoice("offline", None, None, "anthropic needs ANTHROPIC_API_KEY, which is not set")
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError:
            return _not_installed("anthropic")

        name = model or DEFAULT_ANTHROPIC_MODEL
        # Sampling parameters are left unset: current Claude models reject temperature/top_p.
        chat = ChatAnthropic(model=name, max_tokens=4096, timeout=REQUEST_TIMEOUT_S)
        return LLMChoice("anthropic", name, chat, "Anthropic API")

    from langchain.chat_models import init_chat_model

    try:
        chat = init_chat_model(model, model_provider=provider)
    except (ImportError, ValueError) as exc:
        log.warning("cannot create a %s model: %s", provider, exc)
        return LLMChoice("offline", None, None, f"cannot create a {provider} model ({exc})")
    return LLMChoice(provider, model, chat, f"{provider} via init_chat_model")
