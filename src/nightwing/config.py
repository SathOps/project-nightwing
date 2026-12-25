"""Project paths and .env loading (no extra dependency needed)."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"
SCENARIO_DIR = ROOT / "scenarios"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
DEFAULT_DB = DATA_DIR / "nightwing.db"
DEFAULT_SCENARIO = SCENARIO_DIR / "lakeview_24h.yaml"


def rel(path: str | Path) -> str:
    """Project-relative path for anything written to results/ or the index (no machine-specific prefixes)."""
    p = Path(path)
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def resolve(path: str | Path) -> Path:
    """Inverse of `rel`: project-relative paths are resolved against the project root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_dotenv(path: Path | None = None) -> None:
    """Read KEY=VALUE lines from .env into the environment without overriding real env vars."""
    p = path or ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip().strip('"').strip("'")
        if value and key.strip() not in os.environ:
            os.environ[key.strip()] = value
