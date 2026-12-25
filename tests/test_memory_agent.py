"""Context management, summarisation and the analyst agent (offline and LangChain)."""

from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from nightwing.agent import summarizer
from nightwing.agent.analyst import SecurityAnalyst, check_citations
from nightwing.agent.llm import LLMChoice
from nightwing.agent.memory import approx_tokens

OFFLINE = LLMChoice("offline", None, None, "tests")


# ---------------------------------------------------------------------- memory
@pytest.mark.parametrize("budget", [300, 600, 1200, 3000])
def test_brief_respects_token_budget(toolkit, budget):
    text = toolkit.situation_brief(budget)
    assert approx_tokens(text) <= budget
    assert text.startswith("Site:")


def test_brief_keeps_the_most_important_lines_when_tight(toolkit):
    text = toolkit.situation_brief(300)
    assert "Alerts so far" in text and "critical" in text


def test_window_digests_are_stored(day_run):
    pipe, _ = day_run
    n = pipe.index.count("summaries")
    assert 45 <= n <= 60          # one digest per 15-minute window that had drone coverage (~1 per sortie)


# --------------------------------------------------------------------- summary
def test_one_sentence_summary(toolkit):
    s = summarizer.one_sentence(toolkit)
    assert s.count(". ") == 0 and s.endswith(".")
    for fact in ("blue Ford F150", "twice", "08:01", "17:30", "loitering", "00:01", "east fence"):
        assert fact in s


# --------------------------------------------------------------- offline agent
def test_follow_up_questions_keep_context(toolkit):
    a = SecurityAnalyst(toolkit, OFFLINE)
    first = a.ask("How many times did the blue F150 enter today?", "t")
    assert "2 time(s)" in first.text and "08:01" in first.text
    second = a.ask("When was the second time?", "t")
    assert "17:30" in second.text


def test_what_objects_were_in_the_video(toolkit):
    ans = SecurityAnalyst(toolkit, OFFLINE).ask("What objects were in the video?")
    for label in ("Blue Ford F150", "White Tesla Model 3", "Person in dark hoodie", "Grey smoke"):
        assert label in ans.text
    assert ans.tool_calls == ["list_entities"]


def test_recommendations_are_ranked_by_risk(toolkit):
    text = SecurityAnalyst(toolkit, OFFLINE).ask("What should I do?").text
    lines = [ln for ln in text.splitlines() if ln[:2].strip(".").isdigit()]
    assert "[critical]" in lines[0]
    assert "[pattern]" in text


def test_time_grounding_check():
    assert check_citations("Seen at 08:01 and 9:15", "frames 08:01 ... 09:15") == []
    assert check_citations("It arrived at 03:47", "nothing at that time") == ["03:47"]


# ----------------------------------------------------------- LangChain agent
class ScriptedModel(BaseChatModel):
    """Deterministic stand-in for an LLM: returns queued messages, records what it was sent."""

    script: list[AIMessage]
    seen: list[Any] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.seen.append(messages)
        return ChatResult(generations=[ChatGeneration(message=self.script.pop(0))])


def test_langchain_agent_calls_tools_and_gets_the_brief(toolkit):
    model = ScriptedModel(script=[
        AIMessage(content="", tool_calls=[{"name": "entity_profile", "args": {"description": "blue F150"}, "id": "c1"}]),
        AIMessage(content="The blue Ford F150 entered twice, at 08:01 and 17:30."),
    ], seen=[])
    agent = SecurityAnalyst(toolkit, LLMChoice("scripted", "test", model, "tests"))
    ans = agent.ask("How many times did the F150 come in?", "lc")
    assert ans.tool_calls == ["entity_profile"]
    assert ans.text.endswith("17:30.") and ans.grounded
    system = model.seen[0][0].content
    assert "Situation brief" in system and "Lakeview Estate" in system
    tool_msg = model.seen[1][-1].content
    assert "ENTERED THE PROPERTY 2 TIME(S)" in tool_msg


def test_hallucinated_time_is_flagged(toolkit):
    model = ScriptedModel(script=[AIMessage(content="A red bus arrived at 03:47.")], seen=[])
    ans = SecurityAnalyst(toolkit, LLMChoice("scripted", "test", model, "tests")).ask("anything odd?", "h")
    assert ans.unverified_refs == ["03:47"] and not ans.grounded


def test_llm_failure_falls_back_to_offline(toolkit):
    model = ScriptedModel(script=[], seen=[])       # pop from empty list -> raises inside the agent
    ans = SecurityAnalyst(toolkit, LLMChoice("scripted", "test", model, "tests")).ask("show critical alerts", "f")
    assert ans.mode.startswith("offline (LLM error") and "critical" in ans.text


def test_clip_summary_without_llm():
    recs = [{"t_s": 0, "caption": "A street with houses.", "objects": [{"class": "vehicle", "subtype": "car"}]},
            {"t_s": 30, "caption": "A red car parked by a house.", "objects": [{"subtype": "car"}]},
            {"t_s": 60, "caption": "A person walking on the pavement.", "objects": [{"class": "person"}]}]
    s = summarizer.clip_summary(recs)
    assert s.startswith("A 60-second clip (3 keyframes) mostly showing cars")


def test_invented_frame_number_is_flagged():
    assert check_citations("Review frame #12345 at 14:30", "seen at 14:30 (frame #1499)") == ["#12345"]
    assert check_citations("See frame 1499.", "e.g. #1499") == []
