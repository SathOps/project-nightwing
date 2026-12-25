"""Client that streams the simulated day into a running service over HTTP."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..models import Telemetry
from ..simulation.scenario import Scenario
from ..simulation.simulator import Simulator
from ..site import PropertyMap

MAX_ITEMS = 1000      # per request, within the service's own limits


def replay_scenario(url: str, scenario: Path, prop: PropertyMap, batch_s: float = 60.0, speed: float = 0.0,
                    api_key: str | None = None, on_alert: Callable[[dict[str, Any]], None] | None = None) -> Counter:
    if not url.startswith(("http://", "https://")):
        raise ValueError("the URL must start with http:// or https://")
    totals: Counter = Counter()
    batch: dict[str, list[dict[str, Any]]] = {"telemetry": [], "frames": []}
    started = None

    def send() -> None:
        reply = _post(f"{url.rstrip('/')}/v1/ingest", batch, api_key)
        totals.update(telemetry=reply["telemetry"], frames=reply["frames"], duplicates=reply["duplicates"],
                      alerts=len(reply["alerts"]))
        for a in reply["alerts"]:
            if on_alert:
                on_alert(a)
        batch["telemetry"], batch["frames"] = [], []

    for item in Simulator(Scenario.load(scenario), prop).stream():
        if started is None:
            started = item.ts
        elapsed = (item.ts - started).total_seconds()
        if elapsed >= batch_s or len(batch["telemetry"]) + len(batch["frames"]) >= MAX_ITEMS:
            send()
            if speed > 0:
                time.sleep(elapsed / speed)
            started = item.ts
        if isinstance(item, Telemetry):
            batch["telemetry"].append(item.model_dump(mode="json"))
        else:
            batch["frames"].append({"frame_id": item.frame_id, "ts": item.ts.isoformat(), "mission_id": item.mission_id,
                                    "description": item.description, "source": item.source})
    if batch["telemetry"] or batch["frames"]:
        send()
    return totals


def _post(url: str, body: dict[str, Any], api_key: str | None) -> dict[str, Any]:
    headers = {"Content-Type": "application/json", "User-Agent": "nightwing-replay"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 - scheme checked by the caller
            return json.load(r)
    except urllib.error.HTTPError as exc:
        raise OSError(f"HTTP {exc.code}: {exc.read(500).decode(errors='replace')}") from None
