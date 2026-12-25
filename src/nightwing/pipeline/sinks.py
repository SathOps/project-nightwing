"""Where logs and alerts go once the pipeline has produced them."""

from __future__ import annotations

import http.client
import json
import logging
import queue
import threading
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from rich.console import Console
from rich.markup import escape

from ..config import ConfigError
from ..models import Alert, Event, Severity

log = logging.getLogger(__name__)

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
    """JSONL log (one line per event or alert), easy to ship to any SIEM.

    Starts a new file by default; `append=True` continues an existing one across restarts.
    """

    def __init__(self, path: str | Path, append: bool = False):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(path, "a" if append else "w", encoding="utf-8")

    def events(self, events: list[Event]) -> None:
        for e in events:
            self._fh.write(json.dumps({"type": "event", **e.model_dump(mode="json")}) + "\n")
        self._fh.flush()

    def alerts(self, alerts: list[Alert]) -> None:
        for a in alerts:
            self._fh.write(json.dumps({"type": "alert", **a.model_dump(mode="json")}) + "\n")
        self._fh.flush()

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
    """POSTs alerts at or above `min_severity` to a URL as JSON.

    Delivery happens on a background thread with retries, so a slow or dead endpoint never
    delays the alert path. Each body is the alert itself plus a one-line `text` rendering.
    `alert_id` is stable across retries: receivers should de-duplicate on it.
    """

    def __init__(self, url: str, min_severity: Severity = Severity.HIGH, timeout_s: float = 5.0,
                 max_attempts: int = 5, backoff_s: float = 1.0, max_queue: int = 1000):
        if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
            raise ConfigError("the webhook URL must start with http:// or https://")
        self.url, self.min, self.timeout = url, min_severity, timeout_s
        self.max_attempts, self.backoff_s = max_attempts, backoff_s
        self.sent = self.failures = self.dropped = 0
        self._queue: queue.Queue[Alert | None] = queue.Queue(maxsize=max_queue)
        self._closing = threading.Event()
        self._thread = threading.Thread(target=self._run, name="nightwing-webhook", daemon=True)
        self._thread.start()

    def events(self, events: list[Event]) -> None:
        pass

    def alerts(self, alerts: list[Alert]) -> None:
        for a in alerts:
            if a.severity.rank < self.min.rank:
                continue
            try:
                self._queue.put_nowait(a)
            except queue.Full:
                self.dropped += 1
                log.error("webhook queue is full, dropped %s", a.alert_id)

    def _run(self) -> None:
        while (alert := self._queue.get()) is not None:
            if self._deliver(alert):
                self.sent += 1
            else:
                self.failures += 1

    def _deliver(self, alert: Alert) -> bool:
        payload = alert.model_dump(mode="json")
        payload["text"] = f"[{alert.severity.value.upper()}] {alert.message}"
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json", "User-Agent": "nightwing"})
        for attempt in range(1, self.max_attempts + 1):
            try:
                urllib.request.urlopen(req, timeout=self.timeout).close()  # noqa: S310 - scheme checked above
                return True
            except (OSError, http.client.HTTPException) as exc:     # HTTPError and timeouts are OSErrors
                code = getattr(exc, "code", None)
                permanent = code is not None and 400 <= code < 500 and code not in (408, 429)
                # the URL can hold a secret token, so log only what went wrong
                log.warning("webhook attempt %d/%d for %s failed: %s", attempt, self.max_attempts, alert.alert_id,
                            f"HTTP {code}" if code else type(exc).__name__)
                if permanent or attempt == self.max_attempts:
                    break
                # when shutting down, retry at once instead of waiting out the backoff
                self._closing.wait(self.backoff_s * 2 ** (attempt - 1))
        log.error("webhook gave up on %s", alert.alert_id)
        return False

    def close(self, timeout_s: float = 15.0) -> None:
        """Deliver what is queued, waiting at most `timeout_s`."""
        self._closing.set()
        try:
            self._queue.put(None, timeout=timeout_s)
        except queue.Full:
            return
        self._thread.join(timeout_s)
