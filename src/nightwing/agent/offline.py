"""Rule-based analyst used when no LLM is available.

It answers the common question shapes by routing to the same toolkit the LLM
agent uses, and keeps a little per-thread state so follow-ups like
"when was the second time?" resolve to the entity discussed last.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import summarizer
from .toolkit import AnalystToolkit

_PRONOUN = re.compile(r"\b(it|its|they|them|that (?:car|truck|vehicle|person|one)|he|she|him|her|this)\b")
_ORDINAL = {"first": 0, "second": 1, "third": 2, "fourth": 3, "last": -1, "latest": -1}


@dataclass
class _Thread:
    last_entity: str | None = None
    history: list[tuple[str, str]] = field(default_factory=list)


class OfflineAnalyst:
    def __init__(self, tk: AnalystToolkit):
        self.tk = tk
        self.threads: dict[str, _Thread] = {}

    def ask(self, question: str, thread_id: str = "default") -> tuple[str, list[str]]:
        th = self.threads.setdefault(thread_id, _Thread())
        q = question.lower().strip()
        tools: list[str] = []

        frame = re.search(r"frame\s*#?\s*(\d+)", q)
        if frame:
            tools.append("frame_details")
            return self._done(th, question, self.tk.frame_details(int(frame.group(1))), tools)

        if re.search(r"\b(recommend|should (?:i|we)|next steps|what to do|advice|suggest)", q):
            tools.append("recommend_actions")
            return self._done(th, question, "Recommended actions, highest risk first:\n" + self.tk.recommend_actions(), tools)

        if re.search(r"\b(flight|safety|battery|wind|gps|gnss|geofence|link|altitude)\b", q) and \
                re.search(r"\b(drone|flight|problem|issue|safety)\b", q):
            tools.append("list_alerts")
            return self._done(th, question, "Flight-safety alerts:\n" + self.tk.list_alerts("info", category="safety"), tools)

        if re.search(r"\bbetween\b.*\band\b|\bfrom\b.*\bto\b", q) and re.search(r"happen|summar|recap|overview", q):
            times = re.findall(r"(\d{1,2}:\d{2})", q)
            tools.append("timeline")
            return self._done(th, question, self.tk.timeline(*(times + [None, None])[:2]), tools)

        if re.search(r"\b(summar|overview|what happened|recap|brief)", q) and not re.search(r"\bbetween\b", q):
            tools.append("summary")
            text = summarizer.one_sentence(self.tk) + "\n\nKey events:\n" + "\n".join(
                f"- {e}" for e in summarizer.key_events(self.tk))
            return self._done(th, question, text, tools)

        if re.search(r"\b(objects?|entities|what (?:did you|was) (?:see|seen|in)|what was in|who was)\b", q) \
                and not re.search(r"\b(alert|truck|car|person|people)\b", q):
            tools.append("list_entities")
            return self._done(th, question, self.tk.list_entities(), tools)

        if re.search(r"\b(alerts?|alarms?|incidents?|threats?)\b", q):
            sev = next((s for s in ("critical", "high", "medium", "low") if s in q), "info")
            tools.append("list_alerts")
            return self._done(th, question, self.tk.list_alerts(sev), tools)

        # entity-centric: "how many times did the blue F150 enter", "when was the second time?"
        about = self._entity_from(q, th)
        if about and re.search(r"\b(how many|how often|times|when|visits?|enter|arriv|leave|left|profile|who|where)\b", q):
            tools.append("entity_profile")
            th.last_entity = about["entity_id"]
            return self._done(th, question, self._entity_answer(q, about), tools)

        tools.append("search_footage")
        res = self.tk.search_footage(question)
        hits = self.tk.search.resolve_entity(question)
        if len(hits) == 1:
            th.last_entity = hits[0]["entity_id"]
        return self._done(th, question, res, tools)

    # ------------------------------------------------------------------ helpers
    def _entity_from(self, q: str, th: _Thread):
        hits = self.tk.search.resolve_entity(q)
        hits = [h for h in hits if h["sightings"] >= 2] or hits
        if len(hits) >= 1 and not (_PRONOUN.search(q) and th.last_entity and len(hits) > 1):
            # prefer the most-described match (e.g. "blue F150" over a bare "pickup")
            return max(hits, key=lambda e: (len(e["visits"]), e["sightings"]))
        if th.last_entity and (_PRONOUN.search(q) or re.search(r"\b(second|third|first|last) (time|visit)\b", q)):
            return self.tk.search.entity(th.last_entity)
        return None

    def _entity_answer(self, q: str, e: dict) -> str:
        visits = e["visits"]
        label = e["label"]
        z = self.tk.zname
        ordinal = next((v for k, v in _ORDINAL.items() if re.search(rf"\b{k}\b", q)), None)
        if ordinal is not None and visits:
            try:
                v = visits[ordinal]
            except IndexError:
                return f"The {label} only visited {len(visits)} time(s)."
            idx = ordinal + 1 if ordinal >= 0 else len(visits)
            return (f"Visit {idx} of the {label}: arrived {v['start'][11:16]}, last seen {v['end'][11:16]}, "
                    f"route {' -> '.join(z(x) for x in v['zones'])} ({v['frames']} frames).")
        if re.search(r"\b(how many|how often|times)\b", q):
            times = ", ".join(v["start"][11:16] for v in visits)
            return f"The {label} ({e['entity_id']}) came onto the property {len(visits)} time(s): {times}."
        return self.tk.entity_profile(e["entity_id"])

    def _done(self, th: _Thread, q: str, a: str, tools: list[str]) -> tuple[str, list[str]]:
        th.history.append((q, a))
        return a, tools
