"""Where logs and alerts go once the pipeline has produced them."""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from rich.console import Console
from rich.markup import escape

from ..models import Alert, Event, Severity

_SEV_STYLE = {
    Severity.INFO: "dim", Severity.LOW: "cyan", Severity.MEDIUM: "yellow",
    Severity.HIGH: "bold red", Severity.CRITICAL: "bold white on red",
}


class Sink(Protocol):
    def events(self, events: list[Event]) -> None: ...
    def alerts(self, alerts: list[Alert]) -> None: ...
    def close(self) -> None: ...


class ConsoleSink:
    """Live log in the terminal. `show_events` controls whether routine sightings print."""

    def __init__(self, console: Console | None = None, show_events: bool = True,
                 event_kinds: tuple[str, ...] = ("new_entity", "arrival", "sighting", "departure")):
        self.console = console or Console(highlight=False)
        self.show_events = show_events
        self.kinds = event_kinds

    def events(self, events: list[Event]) -> None:
        if not self.show_events:
            return
        for e in events:
            if e.kind in self.kinds:
                self.console.print(f"[dim]{e.ts:%H:%M:%S}[/]  [green]LOG  [/] {escape(e.message)}")

    def alerts(self, alerts: list[Alert]) -> None:
        for a in alerts:
            style = _SEV_STYLE[a.severity]
            self.console.print(
                f"[dim]{a.ts:%H:%M:%S}[/]  [{style}]ALERT[/] [{style}]{a.severity.value.upper():<8}[/] {escape(a.message)}")
            if a.recommendation:
                self.console.print(f"           [dim]-> {escape(a.recommendation)}[/]")

    def close(self) -> None:
        pass


class JsonlSink:
    """Append-only JSONL log (one line per event or alert), easy to ship to any SIEM."""

    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(path, "w", encoding="utf-8")

    def events(self, events: list[Event]) -> None:
        for e in events:
            self._fh.write(json.dumps({"type": "event", **e.model_dump(mode="json")}) + "\n")

    def alerts(self, alerts: list[Alert]) -> None:
        for a in alerts:
            self._fh.write(json.dumps({"type": "alert", **a.model_dump(mode="json")}) + "\n")

    def close(self) -> None:
        self._fh.close()


class CallbackSink:
    def __init__(self, on_event: Callable[[Event], None] | None = None, on_alert: Callable[[Alert], None] | None = None):
        self.on_event, self.on_alert = on_event, on_alert

    def events(self, events: list[Event]) -> None:
        if self.on_event:
            for e in events:
                self.on_event(e)

    def alerts(self, alerts: list[Alert]) -> None:
        if self.on_alert:
            for a in alerts:
                self.on_alert(a)

    def close(self) -> None:
        pass


class WebhookSink:
    """POSTs alerts at or above `min_severity` to a URL (Slack/Teams/PagerDuty-style relay)."""

    def __init__(self, url: str, min_severity: Severity = Severity.HIGH, timeout_s: float = 3.0):
        self.url, self.min, self.timeout = url, min_severity, timeout_s
        self.failures = 0

    def events(self, events: list[Event]) -> None:
        pass

    def alerts(self, alerts: list[Alert]) -> None:
        for a in alerts:
            if a.severity.rank < self.min.rank:
                continue
            body = json.dumps(a.model_dump(mode="json")).encode()
            req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
            try:
                urllib.request.urlopen(req, timeout=self.timeout).close()  # noqa: S310 - operator-configured URL
            except OSError:
                self.failures += 1   # never let a flaky webhook stall the pipeline

    def close(self) -> None:
        pass
