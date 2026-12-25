"""LangChain tool definitions for the analyst agent.

Kept deliberately few (eight) and with flat, typed arguments: small local
models pick the right tool far more reliably from a short menu with clear
descriptions than from a long one.
"""

from __future__ import annotations

from langchain_core.tools import BaseTool, tool

from .toolkit import AnalystToolkit


def build_tools(tk: AnalystToolkit) -> list[BaseTool]:
    @tool
    def search_footage(query: str) -> str:
        """Search the indexed drone footage with a plain-English query, e.g. "show all truck events",
        "people at the main gate after 10pm", "blue Ford F150", "ladder". Returns sightings grouped per
        entity with times, zones and frame numbers."""
        return tk.search_footage(query)

    @tool
    def find_sightings(object_class: str = "", color: str = "", make: str = "", model: str = "", zone: str = "",
                       action: str = "", start_time: str = "", end_time: str = "") -> str:
        """Structured search over detections. object_class is one of vehicle, person, animal, package, hazard.
        zone is a place name such as "main gate" or "garage". action is e.g. entering, exiting, parked, loitering,
        climbing, walking. Times are HH:MM (24h). Leave any argument empty to ignore it."""
        return tk.find_sightings(object_class, color, make, model, zone, action, start_time, end_time)

    @tool
    def list_alerts(min_severity: str = "info", start_time: str = "", end_time: str = "", category: str = "") -> str:
        """List alerts raised by the rule engine. min_severity: info, low, medium, high or critical.
        category: security or safety (empty for both). Times are HH:MM (24h)."""
        return tk.list_alerts(min_severity, start_time, end_time, category)

    @tool
    def entity_profile(description: str) -> str:
        """Everything known about one tracked entity: visits (arrival/departure times and route), sightings,
        actions, allowlist/watchlist status and related alerts. Pass an id like "veh-002" or a description
        like "blue F150" or "person in dark hoodie". Use this for "how many times / when did X ..." questions."""
        return tk.entity_profile(description)

    @tool
    def list_entities(object_class: str = "") -> str:
        """List every confirmed object tracked in the footage (vehicles, people, animals, packages, hazards)
        with visit counts. Use for "what objects were in the video?". object_class optionally filters."""
        return tk.list_entities(object_class)

    @tool
    def frame_details(frame_id: int) -> str:
        """Show one frame: its caption, the detections parsed from it, the camera zone and the drone pose."""
        return tk.frame_details(frame_id)

    @tool
    def timeline(start_time: str = "", end_time: str = "") -> str:
        """Chronological digest of what happened, in 15-minute windows, optionally between HH:MM times.
        Routine windows are omitted. Use for "what happened between X and Y" questions."""
        return tk.timeline(start_time, end_time)

    @tool
    def recommend_actions() -> str:
        """Prioritised, concrete security and safety recommendations derived from today's alerts and patterns."""
        return tk.recommend_actions()

    return [search_footage, find_sightings, list_alerts, entity_profile, list_entities, frame_details, timeline,
            recommend_actions]
