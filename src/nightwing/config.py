"""Paths, environment loading and the shared configuration error.

Where things live, in order of precedence:

    NIGHTWING_HOME         working directory for data/ and results/ (default: the source
                           checkout when running from one, else the current directory)
    NIGHTWING_CONFIG_DIR   directory holding property.yaml and rules.yaml (default:
                           $NIGHTWING_HOME/config, else the ones shipped with Nightwing)

NIGHTWING_HOME decides where `.env` is read from, so it has to be a real environment
variable; everything else may be set in `.env`.
"""

from __future__ import annotations

import os
from pathlib import Path

_CHECKOUT = Path(__file__).resolve().parents[2]
_IN_CHECKOUT = (_CHECKOUT / "pyproject.toml").is_file() and (_CHECKOUT / "config" / "property.yaml").is_file()
# default site, rules, scenario and theme: the repository itself, or the copy the wheel build puts in the package
_DEFAULTS = _CHECKOUT if _IN_CHECKOUT else Path(__file__).resolve().parent / "_defaults"


class ConfigError(ValueError):
    """A configuration file is missing, malformed or inconsistent. The message says what to fix."""


def _home() -> Path:
    env = os.environ.get("NIGHTWING_HOME")
    if env:
        return Path(env).expanduser().resolve()
    return _CHECKOUT if _IN_CHECKOUT else Path.cwd()


ROOT = _home()
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
DEFAULT_DB = DATA_DIR / "nightwing.db"
DEFAULT_LIVE_DB = DATA_DIR / "live.db"


def _own_or_default(directory: str, file: str) -> Path:
    """The directory under the project home if it holds `file`, else the one shipped with Nightwing."""
    own = ROOT / directory
    return own if (own / file).is_file() else _DEFAULTS / directory


DEFAULT_SCENARIO = _own_or_default("scenarios", "lakeview_24h.yaml") / "lakeview_24h.yaml"


def config_dir() -> Path:
    env = os.environ.get("NIGHTWING_CONFIG_DIR")
    return Path(env).expanduser().resolve() if env else _own_or_default("config", "property.yaml")


def property_path() -> Path:
    return config_dir() / "property.yaml"


def rules_path() -> Path:
    return config_dir() / "rules.yaml"


def streamlit_dir() -> Path:
    """Directory to start Streamlit from, so it finds .streamlit/config.toml (the dashboard theme)."""
    return _own_or_default(".streamlit", "config.toml").parent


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
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if value and key not in os.environ:
            os.environ[key] = value


def env_number(name: str, default: float | None = None) -> float | None:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from None
