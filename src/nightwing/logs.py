"""Operational logging (separate from the alert stream, which goes through sinks).

    NIGHTWING_LOG_LEVEL    DEBUG | INFO | WARNING (default) | ERROR
    NIGHTWING_LOG_FORMAT   text (default) | json, one object per line for log shippers
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(), "logger": record.name, "message": record.getMessage(),
        }
        if record.exc_info:
            out["exception"] = self.formatException(record.exc_info)
        return json.dumps(out, ensure_ascii=False)


def setup_logging(level: str | None = None, fmt: str | None = None) -> None:
    """Send the `nightwing` and `uvicorn` loggers to stderr in one format. Safe to call more than once."""
    name = (level or os.environ.get("NIGHTWING_LOG_LEVEL") or "WARNING").upper()
    handler = logging.StreamHandler(sys.stderr)
    if (fmt or os.environ.get("NIGHTWING_LOG_FORMAT") or "text").lower() == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    for logger in ("nightwing", "uvicorn"):
        log = logging.getLogger(logger)
        log.handlers[:] = [handler]
        log.setLevel(getattr(logging, name, logging.WARNING))
    for logger in ("uvicorn.error", "uvicorn.access"):       # uvicorn's defaults give these their own format
        log = logging.getLogger(logger)
        log.handlers.clear()
        log.propagate = True
