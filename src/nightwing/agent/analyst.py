"""The Security Analyst agent.

A LangChain tool-calling agent (`create_agent`) over the frame index, with
four layers of context management so it behaves the same on a 1-hour clip
or a week of patrols:

1. Situation brief      a bounded digest (alerts, entities, salient 15-min windows)
                        injected fresh into the system prompt on every model call
2. Retrieval tools      detail is pulled on demand (search, profiles, frames)
                        instead of being pasted into the prompt
3. Tool-output pruning  old tool results are cleared once the conversation grows
4. Summarisation        long chats are compacted, keeping the latest turns verbatim

Follow-up questions work because each conversation is a LangGraph thread with a
checkpointer, so "when was the second time?" sees the previous turn.

If no LLM is configured (or the call fails) the OfflineAnalyst answers instead.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage

from . import summarizer
from .llm import LLMChoice, make_chat_model
from .offline import OfflineAnalyst
from .toolkit import AnalystToolkit
from .tools import build_tools

log = logging.getLogger(__name__)
MAX_THREADS = 200        # conversations kept in memory; the least recently used one is forgotten first

SYSTEM_PROMPT = """You are Nightwing, the security analyst for a property patrolled by a docked drone.
You answer questions about the drone's footage, the alerts it raised and what the owner should do next.

How to work:
- Ground every statement in tool results or the situation brief below. Never invent times, plates, people or vehicles.
- Use tools for anything specific: search_footage or find_sightings for "show/find" questions, entity_profile for
  "how many times / when did X", list_entities for "what objects were seen", list_alerts for alerts,
  timeline for "what happened between", recommend_actions for advice, frame_details to cite a frame.
- Advice ("what should I do", "next steps"): ALWAYS call recommend_actions first; rank by risk across the whole
  day, not just the last thing discussed.
- Questions about the drone itself (battery, wind, GPS, link, geofence, altitude): call list_alerts with
  category="safety" - the brief only shows the most severe alerts.
- Counting rule: "how many times did X enter/visit/come" is answered ONLY from entity_profile's visit count.
  A sighting is one patrol pass that saw something; several sightings belong to the same visit.
- Alerts with "(escalated)" are the same incident getting worse, not a new incident.
- Cite times as HH:MM and frames as #123 when you have them, copying them exactly from tool output.
- If the tools return nothing, say so plainly.
- Be brief: 2-6 sentences or a short list. Lead with the answer.
- Recommendations must be concrete (who does what, where, by when) and ordered by risk.
- Earlier turns of this conversation are context: resolve "it", "that car", "the second time" against them."""


_PREFETCH = [
    (re.compile(r"\b(recommend|what should (?:i|we) do|next steps?|what to do|advice|priorit)"),
     "recommend_actions", lambda tk: tk.recommend_actions()),
    (re.compile(r"\b(drone|flight)\b.*\b(safety|problem|issue|fault|health|battery|wind|gps|geofence)"
                r"|\b(battery|geofence|gps|wind|link quality)\b"),
     "list_alerts(category=safety)", lambda tk: tk.list_alerts("info", category="safety")),
]


@dataclass
class Answer:
    text: str
    mode: str
    tool_calls: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0
    unverified_refs: list[str] = field(default_factory=list)   # cited times / frame numbers not in the evidence

    @property
    def grounded(self) -> bool:
        return not self.unverified_refs


_HHMM = re.compile(r"\b([01]?\d|2[0-3]):[0-5]\d\b")
_FRAME = re.compile(r"(?:#|\bframe\s+#?)(\d{2,7})\b", re.I)


def check_citations(answer: str, evidence: str) -> list[str]:
    """Times and frame numbers the answer cites that appear nowhere in the evidence the model was given.

    A cheap but effective hallucination tripwire: an analyst that cites 03:47 or frame #12345
    when no tool output or brief line contains them has made them up.
    """
    have_t = {m.group(0).zfill(5) for m in _HHMM.finditer(evidence)}
    have_f = {m.group(1) for m in _FRAME.finditer(evidence)}
    bad_t = {m.group(0).zfill(5) for m in _HHMM.finditer(answer)} - have_t
    bad_f = {f"#{m.group(1)}" for m in _FRAME.finditer(answer) if m.group(1) not in have_f}
    return sorted(bad_t) + sorted(bad_f)


class SecurityAnalyst:
    def __init__(self, toolkit: AnalystToolkit, llm: LLMChoice | None = None, brief_budget: int = 1200):
        self.tk = toolkit
        self.llm = llm if llm is not None else make_chat_model()
        self.brief_budget = brief_budget
        self.offline = OfflineAnalyst(toolkit)
        self._threads: OrderedDict[str, None] = OrderedDict()
        self._threads_lock = threading.Lock()
        self._saver = None
        self.agent = self._build_agent() if self.llm.chat is not None else None

    @property
    def mode(self) -> str:
        return f"{self.llm.provider}:{self.llm.model}" if self.agent else "offline"

    # ------------------------------------------------------------------ build
    def _build_agent(self):
        from langchain.agents import create_agent
        from langchain.agents.middleware import (
            ClearToolUsesEdit,
            ContextEditingMiddleware,
            ModelCallLimitMiddleware,
            ModelRequest,
            SummarizationMiddleware,
            dynamic_prompt,
        )
        from langgraph.checkpoint.memory import InMemorySaver

        tk, budget = self.tk, self.brief_budget

        @dynamic_prompt
        def prompt_with_brief(request: ModelRequest) -> str:
            return f"{SYSTEM_PROMPT}\n\n## Situation brief (auto-generated, bounded)\n{tk.situation_brief(budget)}"

        middleware = [
            prompt_with_brief,
            ContextEditingMiddleware(edits=[ClearToolUsesEdit(trigger=5000, keep=3)]),
            SummarizationMiddleware(model=self.llm.chat, trigger=("tokens", 7000), keep=("messages", 10)),
            ModelCallLimitMiddleware(run_limit=8, exit_behavior="end"),
        ]
        self._saver = InMemorySaver()
        return create_agent(self.llm.chat, build_tools(tk), middleware=middleware, checkpointer=self._saver,
                            name="nightwing_analyst")

    def _touch_thread(self, thread_id: str) -> None:
        with self._threads_lock:
            self._threads[thread_id] = None
            self._threads.move_to_end(thread_id)
            old = [self._threads.popitem(last=False)[0] for _ in range(len(self._threads) - MAX_THREADS)]
        for tid in old:
            self.offline.threads.pop(tid, None)
            if self._saver is not None:
                self._saver.delete_thread(tid)

    # --------------------------------------------------------------- public
    def _prefetch(self, question: str) -> tuple[str, list[str]]:
        """Deterministic routing for intents where a small model is unreliable at choosing the tool.

        Measured on the question set: qwen2.5:7b sometimes answers advice or drone-health questions
        from memory, or tells the user to "call recommend_actions", instead of calling it. For those
        intents the tool is run up front and its output is attached to the question; the model
        still decides how to answer and may call more tools.
        """
        q = question.lower()
        for pattern, name, fn in _PREFETCH:
            if pattern.search(q):
                return f"{question}\n\n[Tool output already retrieved - {name}]\n{fn(self.tk)}", [name]
        return question, []

    def ask(self, question: str, thread_id: str = "default") -> Answer:
        t0 = time.perf_counter()
        self._touch_thread(thread_id)
        if self.agent is not None:
            try:
                content, prefetched = self._prefetch(question)
                result = self.agent.invoke(
                    {"messages": [{"role": "user", "content": content}]},
                    config={"configurable": {"thread_id": thread_id}, "recursion_limit": 30},
                )
                msgs = result["messages"]
                # tool calls made in *this* turn: everything after the last human message
                last_human = max(i for i, m in enumerate(msgs) if m.type == "human")
                turn = msgs[last_human:]
                calls = prefetched + [tc["name"] for m in turn if isinstance(m, AIMessage) for tc in (m.tool_calls or [])]
                final = next((m for m in reversed(turn) if isinstance(m, AIMessage) and _text(m)), None)
                if final is not None:
                    # evidence = this thread's tool outputs and messages + the brief the model saw
                    # never count the model's own words as evidence for themselves
                    evidence = "\n".join(str(m.content) for m in msgs if m.type in ("tool", "human"))
                    evidence += "\n" + self.tk.situation_brief(self.brief_budget)
                    text = _text(final)
                    return Answer(text, self.mode, calls, time.perf_counter() - t0, check_citations(text, evidence))
            except Exception as exc:  # noqa: BLE001 - degrade to offline rather than fail the user
                log.exception("%s failed; answering offline", self.mode)
                text, calls = self.offline.ask(question, thread_id)
                return Answer(text, f"offline (LLM error: {type(exc).__name__})", calls, time.perf_counter() - t0)
        text, calls = self.offline.ask(question, thread_id)
        return Answer(text, "offline", calls, time.perf_counter() - t0)

    def summary(self) -> Answer:
        t0 = time.perf_counter()
        if self.llm.chat is not None:
            return Answer(summarizer.polish(self.tk, self.llm.chat), self.mode, [], time.perf_counter() - t0)
        return Answer(summarizer.one_sentence(self.tk), "offline", [], time.perf_counter() - t0)


def _text(m: AIMessage) -> str:
    c = m.content
    if isinstance(c, str):
        return c.strip()
    parts = [p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text"]
    return "\n".join(parts).strip()
