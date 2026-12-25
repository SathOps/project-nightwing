"""Nightwing dashboard (Streamlit).

    streamlit run src/nightwing/dashboard/app.py -- --db data/nightwing.db
    (or: nightwing dashboard)

Tabs: Overview | 3D replay | Search | Analyst | Real video | Flight safety
"""

from __future__ import annotations

import argparse
import html
import json
import random
import sqlite3
import sys
import threading
from datetime import timedelta
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from nightwing.agent import summarizer
from nightwing.agent.analyst import SecurityAnalyst
from nightwing.agent.llm import make_chat_model
from nightwing.agent.toolkit import AnalystToolkit
from nightwing.config import DATA_DIR, DEFAULT_DB, RESULTS_DIR, ConfigError, load_dotenv, resolve
from nightwing.dashboard import scene3d
from nightwing.indexing.store import FrameIndex, ts_str
from nightwing.logs import setup_logging
from nightwing.rules.engine import load_rules
from nightwing.site import PropertyMap

ASSETS = Path(__file__).parent / "assets"
LOGO_SVG = ASSETS / "nightwing_logo.svg"
LOGO_PNG = ASSETS / "nightwing_logo.png"

load_dotenv()
setup_logging()
st.set_page_config(page_title="Nightwing · Drone security analyst", page_icon=str(LOGO_PNG), layout="wide",
                   initial_sidebar_state="expanded")

# Palette: categorical slots 1-3 (dark steps) for object classes; fixed status steps for severity.
CLASS_COLORS = {"vehicle": "#3987e5", "person": "#d95926", "other": "#199e70"}
SEVERITY_COLORS = {"critical": "#d03b3b", "high": "#ec835a", "medium": "#fab219", "low": "#6da7ec", "info": "#9a9893"}
SEVERITY_RANK = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}

PROVIDERS = {"auto": "Auto (from .env)", "ollama": "Local · Ollama", "gemini": "Hosted · Gemini",
             "anthropic": "Hosted · Claude", "offline": "Offline · no LLM"}

CSS = """
<style>
/* local fonts only: the page must not call out to a font CDN */
:root { --nw-bg: #0b0e13; --nw-card: #131821; --nw-card2: #182030; --nw-line: #232b38; --nw-line2: #2e3a4c;
        --nw-ink: #e6e8eb; --nw-ink2: #94a0b0; --nw-accent: #3987e5; --nw-accent2: #7cb4f5;
        --nw-font: 'Inter', 'Source Sans', -apple-system, 'Segoe UI', sans-serif;
        --nw-mono: 'JetBrains Mono', 'SFMono-Regular', Menlo, monospace; }
html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp [data-testid="stMarkdownContainer"] { font-family: var(--nw-font); }
.stApp code, .stApp pre, .stApp pre code { font-family: var(--nw-mono) !important; }
.stApp { background: radial-gradient(1400px 600px at 70% -10%, rgba(57,135,229,.07), transparent 60%), #0e1116; }

header[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { padding-top: 3.4rem; padding-bottom: 2rem; max-width: 1480px; }
section[data-testid="stSidebar"] { background: var(--nw-bg); border-right: 1px solid var(--nw-line); }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: .5rem; }

/* hero */
.nw-hero { position: relative; overflow: hidden; border: 1px solid var(--nw-line); border-radius: 18px;
  padding: 22px 26px; margin-bottom: 14px;
  background: radial-gradient(1100px 320px at 88% -60%, rgba(57,135,229,.30), transparent 60%),
              radial-gradient(600px 240px at -5% 130%, rgba(217,89,38,.13), transparent 60%),
              linear-gradient(180deg, #121823, #0f141c); box-shadow: 0 10px 40px rgba(0,0,0,.35); }
.nw-hero::after { content: ""; position: absolute; inset: 0; pointer-events: none; opacity: .5;
  background-image: linear-gradient(rgba(255,255,255,.025) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255,255,255,.025) 1px, transparent 1px);
  background-size: 28px 28px; mask-image: linear-gradient(90deg, transparent, #000 60%); }
.nw-hero .brand { display: flex; align-items: center; gap: 18px; position: relative; z-index: 1; }
.nw-hero .brand svg { width: 60px; height: 60px; flex: none; filter: drop-shadow(0 8px 22px rgba(57,135,229,.40)); }
.nw-hero .eyebrow { font-size: 11.5px; letter-spacing: .18em; text-transform: uppercase; color: var(--nw-accent2); font-weight: 700; }
.nw-hero h1 { margin: 2px 0 4px; padding: 0; font-size: 32px; line-height: 1.12; font-weight: 800; letter-spacing: -.02em; }
.nw-hero .sub { color: var(--nw-ink2); font-size: 13.5px; }
.nw-hero .sub code { background: rgba(57,135,229,.12); color: var(--nw-accent2); padding: 1px 6px; border-radius: 6px; font-size: 12px; }
.nw-hero .status { position: absolute; right: 22px; top: 20px; display: flex; gap: 8px; flex-wrap: wrap;
  justify-content: flex-end; z-index: 1; }
.nw-pill { display: inline-flex; align-items: center; gap: 7px; padding: 5px 11px; border-radius: 999px; font-size: 12px;
  background: rgba(22,28,38,.85); border: 1px solid var(--nw-line2); color: #d3d9e1; white-space: nowrap; }
.nw-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.nw-dot.live { box-shadow: 0 0 0 0 currentColor; animation: nwpulse 2s infinite; }
@keyframes nwpulse { 0% { box-shadow: 0 0 0 0 rgba(208,59,59,.55); } 70% { box-shadow: 0 0 0 7px rgba(208,59,59,0); }
                     100% { box-shadow: 0 0 0 0 rgba(208,59,59,0); } }

/* tabs: segmented control */
div[data-testid="stTabs"] [role="tablist"] { gap: 4px; background: #10151d; border: 1px solid var(--nw-line);
  padding: 4px; border-radius: 13px; width: fit-content; max-width: 100%; overflow-x: auto; margin-bottom: 6px; }
div[data-testid="stTabs"] [data-testid="stTab"] { border-radius: 9px; padding: 7px 14px; transition: background .15s; }
div[data-testid="stTabs"] [data-testid="stTab"] p { font-size: 14px; font-weight: 500; color: #aab4c2; }
div[data-testid="stTabs"] [data-testid="stTab"]:hover { background: #161d28; }
div[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] {
  background: linear-gradient(180deg, #213048, #1a2639); box-shadow: inset 0 0 0 1px rgba(57,135,229,.5); }
div[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] p { color: #fff; font-weight: 600; }
div[data-testid="stTabs"] .react-aria-SelectionIndicator { display: none; }

/* section headers */
.nw-sec { display: flex; align-items: baseline; gap: 4px 10px; margin: 14px 0 10px; flex-wrap: wrap; }
.nw-sec .t { font-size: 17px; font-weight: 700; letter-spacing: -.01em; color: #f1f3f6; white-space: nowrap; }
.nw-sec .s { font-size: 12.5px; color: var(--nw-ink2); }

/* KPI cards */
.nw-kpis { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; margin: 6px 0 14px; }
.nw-kpi { position: relative; overflow: hidden; background: linear-gradient(180deg, #151b25, #121720);
  border: 1px solid var(--nw-line); border-radius: 14px; padding: 14px 16px 13px; transition: transform .15s, border-color .15s; }
.nw-kpi:hover { transform: translateY(-1px); border-color: var(--nw-line2); }
.nw-kpi::before { content: ""; position: absolute; left: 0; right: 0; top: 0; height: 2px;
  background: linear-gradient(90deg, var(--tone, #3987e5), transparent 80%); }
.nw-kpi .label { color: var(--nw-ink2); font-size: 11px; text-transform: uppercase; letter-spacing: .1em; font-weight: 600; }
.nw-kpi .value { font-size: 29px; font-weight: 750; margin-top: 3px; font-variant-numeric: tabular-nums; letter-spacing: -.02em; }
.nw-kpi .note { color: var(--nw-ink2); font-size: 12px; margin-top: 1px; }
@media (max-width: 1000px) { .nw-kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .nw-hero .status { position: static; margin-top: 12px; justify-content: flex-start; } }

.nw-summary { position: relative; background: linear-gradient(180deg, rgba(57,135,229,.11), rgba(57,135,229,.03));
  border: 1px solid rgba(57,135,229,.32); border-radius: 14px; padding: 14px 18px 14px 20px; font-size: 15px;
  line-height: 1.6; margin-bottom: 4px; }
.nw-summary::before { content: ""; position: absolute; left: 0; top: 12px; bottom: 12px; width: 3px; border-radius: 3px;
  background: var(--nw-accent); }
.nw-summary b { color: var(--nw-accent2); font-size: 11px; letter-spacing: .14em; text-transform: uppercase; display: block; margin-bottom: 4px; }

/* alert feed */
.nw-feed { display: flex; flex-direction: column; gap: 8px; max-height: 548px; overflow-y: auto; padding: 0 4px 22px 0;
  mask-image: linear-gradient(180deg, #000 calc(100% - 28px), transparent); }
.nw-feed::-webkit-scrollbar { width: 6px; } .nw-feed::-webkit-scrollbar-thumb { background: #2a3342; border-radius: 6px; }
.nw-alert { display: grid; grid-template-columns: 50px 1fr; gap: 10px; padding: 10px 12px; border-radius: 11px;
  background: linear-gradient(90deg, color-mix(in srgb, var(--sev) 8%, #161c27), #161c27 40%);
  border: 1px solid var(--nw-line); border-left: 3px solid var(--sev); transition: border-color .15s; }
.nw-alert:hover { border-color: var(--nw-line2); border-left-color: var(--sev); }
.nw-alert .t { font-variant-numeric: tabular-nums; color: #dfe4ea; font-weight: 650; font-size: 13px; font-family: var(--nw-mono); }
.nw-alert .chip { display: inline-block; font-size: 10px; font-weight: 750; letter-spacing: .07em; text-transform: uppercase;
  padding: 1px 7px; border-radius: 6px; background: color-mix(in srgb, var(--sev) 20%, transparent); color: #f5f6f8;
  border: 1px solid color-mix(in srgb, var(--sev) 55%, transparent); margin-right: 6px; }
.nw-alert .cat { color: var(--nw-ink2); font-size: 10.5px; text-transform: uppercase; letter-spacing: .07em; }
.nw-alert .msg { font-size: 13.5px; margin-top: 4px; color: #eef0f3; line-height: 1.45; }
.nw-alert .rec { font-size: 12px; margin-top: 5px; color: var(--nw-ink2); line-height: 1.45; }
.nw-alert .rec::before { content: "Recommended  "; color: var(--nw-accent2); font-weight: 600; font-size: 10.5px;
  letter-spacing: .06em; text-transform: uppercase; }

.nw-legend { display: flex; gap: 14px; flex-wrap: wrap; font-size: 12px; color: var(--nw-ink2); margin: 8px 2px 0; }
.nw-legend span { display: inline-flex; align-items: center; gap: 6px; }
.nw-sw { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }
.nw-hint { color: var(--nw-ink2); font-size: 12.5px; line-height: 1.5; margin-top: 6px; }
.nw-empty { border: 1px dashed var(--nw-line2); border-radius: 12px; padding: 14px 16px; color: var(--nw-ink2); font-size: 13px; }

.nw-chips { display: flex; gap: 8px; flex-wrap: wrap; margin: 4px 0 10px; }
.nw-chip { display: inline-flex; gap: 6px; align-items: center; font-size: 12px; color: #cfd6df; padding: 4px 10px;
  border-radius: 999px; background: #151b25; border: 1px solid var(--nw-line); }
.nw-chip b { color: #fff; font-weight: 650; }
.nw-chip.ok { border-color: rgba(12,163,12,.45); color: #9fe39f; }
.nw-chip.warn { border-color: rgba(250,178,25,.5); color: #f6d27a; }

/* sidebar */
.nw-side-brand { display: flex; gap: 12px; align-items: center; padding: 4px 2px 14px; border-bottom: 1px solid var(--nw-line); margin-bottom: 14px; }
.nw-side-brand svg { width: 40px; height: 40px; flex: none; }
.nw-side-brand .n { font-weight: 800; font-size: 17px; letter-spacing: -.01em; }
.nw-side-brand .d { color: var(--nw-ink2); font-size: 12px; }
.nw-side-h { font-size: 10.5px; letter-spacing: .14em; text-transform: uppercase; color: var(--nw-ink2); font-weight: 700; margin: 16px 0 8px; }
.nw-stat { display: flex; justify-content: space-between; gap: 8px; font-size: 12.5px; padding: 6px 0; border-bottom: 1px solid #171d27; }
.nw-stat span:first-child { color: var(--nw-ink2); }
.nw-stat span:last-child { color: #e6e8eb; font-weight: 600; text-align: right; font-variant-numeric: tabular-nums; }

/* widgets */
div[data-testid="stDeckGlJsonChart"] { border: 1px solid var(--nw-line); border-radius: 16px; overflow: hidden;
  background: radial-gradient(900px 500px at 50% 0%, #1a2230, #0e1116); box-shadow: 0 10px 30px rgba(0,0,0,.3); }
div[data-testid="stImage"] img { border-radius: 10px; }
div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
div[data-testid="stVideo"] video, .stVideo video { border-radius: 14px; border: 1px solid var(--nw-line); }
div[data-testid="stChatMessage"] { background: #121821; border: 1px solid var(--nw-line); border-radius: 14px; padding: 12px 14px; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 14px; }
div[data-testid="stExpander"] details { border-radius: 12px; border-color: var(--nw-line); }
.nw-kf { font-size: 12px; color: var(--nw-ink2); margin: 2px 0 4px; font-variant-numeric: tabular-nums; }
.nw-kf b { color: #fff; }
.nw-cap { font-size: 13.5px; line-height: 1.5; color: #e6e8eb; }
.nw-cap.bad { color: #f6d27a; font-style: italic; }
.nw-det { font-size: 12px; color: var(--nw-ink2); margin-top: 6px; line-height: 1.45; }
.nw-foot { margin-top: 28px; padding-top: 14px; border-top: 1px solid var(--nw-line); color: #6f7b8b; font-size: 12px;
  display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }
</style>
"""


def _args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--db", default=str(DEFAULT_DB))
    return p.parse_known_args(sys.argv[1:])[0]


@st.cache_resource
def load_toolkit(db: str) -> AnalystToolkit:
    return AnalystToolkit(FrameIndex(db), PropertyMap.load())


@st.cache_resource
def load_analyst(db: str, provider: str) -> SecurityAnalyst:
    analyst = SecurityAnalyst(load_toolkit(db), make_chat_model(None if provider == "auto" else provider))
    if analyst.llm.provider == "ollama" and analyst.llm.chat is not None:
        # load the local model into memory in the background, so the first question isn't the slow one
        threading.Thread(target=_warm, args=(analyst.llm.chat,), daemon=True).start()
    return analyst


def _warm(chat) -> None:
    try:
        chat.invoke("Reply with OK.")
    except Exception:  # noqa: BLE001, S110 - best effort; a real question will surface any error
        pass


@st.cache_data(show_spinner=False, ttl=15)       # short, because a live index keeps growing
def query_df(db: str, sql: str, params: tuple = ()) -> pd.DataFrame:
    rows = load_toolkit(db).index.query(sql, params)
    return pd.DataFrame([dict(r) for r in rows])


@st.cache_data(show_spinner=False, ttl=60)
def security_indexes() -> list[str]:
    """Indexes under data/ that hold patrol footage (several sorties of telemetry); single-clip video indexes and
    scratch/test DBs are left out."""
    out = []
    for p in sorted(DATA_DIR.glob("*.db")):
        if p.stem.startswith(("test", "check", "dryrun", "tmp")):
            continue
        try:
            with sqlite3.connect(f"file:{p}?mode=ro", uri=True) as con:
                if con.execute("SELECT COUNT(DISTINCT mission_id) FROM telemetry").fetchone()[0] >= 2:
                    out.append(str(p.resolve()))
        except sqlite3.Error:
            continue
    return out


@st.cache_data(show_spinner=False)
def rule_count() -> int:
    try:
        return len(load_rules())
    except ConfigError:      # informational only
        return 0


@st.cache_data(show_spinner="Searching real frames with CLIP...")
def semantic_hits(db: str, query: str, k: int = 6) -> list[dict]:
    from nightwing.indexing.semantic import SemanticIndex

    return [dict(h) for h in SemanticIndex(FrameIndex(db)).search(query, k=k)]


def esc(s) -> str:
    return html.escape(str(s))


def section(title: str, sub: str = "") -> None:
    st.markdown(f'<div class="nw-sec"><span class="t">{esc(title)}</span><span class="s">{esc(sub)}</span></div>',
                unsafe_allow_html=True)


def kpi_grid(items: list[tuple]) -> None:
    """items: (label, value, note[, tone colour])"""
    cells = []
    for it in items:
        label, value, note = it[:3]
        tone = it[3] if len(it) > 3 else "#3987e5"
        cells.append(f'<div class="nw-kpi" style="--tone:{tone}"><div class="label">{esc(label)}</div>'
                     f'<div class="value">{esc(value)}</div><div class="note">{esc(note)}</div></div>')
    st.markdown('<div class="nw-kpis">' + "".join(cells) + "</div>", unsafe_allow_html=True)


def chips(items: list[tuple[str, str] | tuple[str, str, str]]) -> None:
    """items: (label, value[, css class])"""
    st.markdown('<div class="nw-chips">' + "".join(
        f'<span class="nw-chip {it[2] if len(it) > 2 else ""}">{esc(it[0])} <b>{esc(it[1])}</b></span>' for it in items)
        + "</div>", unsafe_allow_html=True)


def alert_card(a: dict, with_rec: bool = True) -> str:
    sev = a["severity"]
    rec = f'<div class="rec">{esc(a["recommendation"])}</div>' if with_rec and a.get("recommendation") else ""
    return (f'<div class="nw-alert" style="--sev:{SEVERITY_COLORS.get(sev, "#9a9893")}"><div class="t">{a["ts"][11:16]}</div>'
            f'<div><span class="chip">{esc(sev)}</span><span class="cat">{esc(a["category"])} · {esc(a["title"])}</span>'
            f'<div class="msg">{esc(a["message"])}</div>{rec}</div></div>')


def alert_feed(alerts: list[dict], with_rec: bool = True, height: int | None = None) -> None:
    if not alerts:
        st.markdown('<div class="nw-empty">No alerts.</div>', unsafe_allow_html=True)
        return
    style = f' style="max-height:{height}px"' if height else ""
    st.markdown(f'<div class="nw-feed"{style}>' + "".join(alert_card(a, with_rec) for a in alerts) + "</div>",
                unsafe_allow_html=True)


def clean_caption(text: str) -> str | None:
    """A VLM caption worth showing, or None when the model returned junk (a stray brace, an empty string)."""
    t = (text or "").strip()
    return None if len(t) < 8 or t[0] in "{[" else t


def captions_vtt(records: list[dict], field: str) -> str:
    """WebVTT track from keyframe records: each caption shows from its keyframe until the next one (max 8 s)."""
    def ts(t: float) -> str:
        return f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{t % 60:06.3f}"

    cues = ["WEBVTT", ""]
    for i, r in enumerate(records):
        start = float(r["t_s"])
        nxt = float(records[i + 1]["t_s"]) if i + 1 < len(records) else start + 4
        end = min(nxt, start + 8) - 0.05
        if isinstance(r[field], str):
            text = clean_caption(r[field]) or "(no usable caption from the VLM)"
        else:
            text = "; ".join(r[field]) or "no objects"
        text = text.replace("-->", "->").strip() or "-"
        cues += [f"{ts(start)} --> {ts(max(end, start + 0.5))}", text, ""]
    return "\n".join(cues)


def legend(items: list[tuple[str, str]]) -> None:
    st.markdown('<div class="nw-legend">' + "".join(
        f'<span><i class="nw-sw" style="background:{c}"></i>{esc(t)}</span>' for t, c in items) + "</div>",
        unsafe_allow_html=True)


def keyframe_card(r: dict, big: bool = False) -> None:
    if r.get("image") and resolve(r["image"]).exists():
        st.image(str(resolve(r["image"])), width="stretch")
    if not big:
        st.markdown(f'<div class="nw-kf"><b>t = {r["t_s"]:.0f} s</b> · frame #{r["frame_id"]} · '
                    f'scene change {r.get("change", "?")} bits</div>', unsafe_allow_html=True)
    cap = clean_caption(r.get("caption", ""))
    st.markdown(f'<div class="nw-cap">{esc(cap)}</div>' if cap else
                '<div class="nw-cap bad">The VLM returned malformed output for this keyframe; nothing was logged from it.</div>',
                unsafe_allow_html=True)
    if r.get("detections"):
        st.markdown(f'<div class="nw-det">→ {esc("; ".join(r["detections"]))}</div>', unsafe_allow_html=True)


st.markdown(CSS, unsafe_allow_html=True)

# ----------------------------------------------------------------------- sidebar
args = _args()
dbs = list(dict.fromkeys([str(resolve(args.db).resolve()), *security_indexes()]))
st.logo(str(LOGO_SVG), size="large", icon_image=str(LOGO_SVG))
if "nw_thread" not in st.session_state:
    st.session_state.nw_thread = 0
with st.sidebar:
    st.markdown('<div class="nw-side-brand"><div><div class="n">Project Nightwing</div>'
                '<div class="d">Drone security analyst agent</div></div></div>', unsafe_allow_html=True)
    provider = st.selectbox("Analyst model", list(PROVIDERS), format_func=PROVIDERS.get,
                            help="Auto uses NIGHTWING_LLM from .env; if that is unset, a Gemini or Claude key if "
                                 "one is set, then local Ollama, then the offline analyst. Every option falls back "
                                 "to the offline analyst if the model call fails.")
    with st.expander("Data source", expanded=False):
        db = st.selectbox("Frame index", dbs, index=0, format_func=lambda p: Path(p).name)
        st.caption("Build or rebuild it with `nightwing run`.")

if not Path(db).exists():
    st.error(f"No index at `{db}`. Build it with `nightwing run`, then reload this page.")
    st.stop()

try:
    tk = load_toolkit(db)
    idx, prop = tk.index, tk.prop
    span = tk.span()
    live = idx.get_meta("source") == "live"
except Exception as exc:  # noqa: BLE001 - a broken or foreign DB should not crash the page
    st.error(f"Could not open `{Path(db).name}` as a Nightwing index ({type(exc).__name__}: {exc}).")
    st.stop()
if span is None:
    st.warning("No frames yet. Send some to the running service, then reload." if live else
               "The index is empty. Run `nightwing run` to fill it.")
    st.stop()

stats = tk.search.stats()
ents = [e for e in tk.search.entities() if e["sightings"] >= 2 or e["object_class"] == "hazard"]
alerts = tk.search.alerts()
n_crit = sum(a["severity"] == "critical" for a in alerts)
analyst = load_analyst(db, provider)
mode = analyst.mode
video_reports = sorted((RESULTS_DIR / "video").glob("*/report.json"))

with st.sidebar:
    st.markdown('<div class="nw-side-h">System</div>' + "".join(
        f'<div class="nw-stat"><span>{esc(k)}</span><span>{esc(v)}</span></div>' for k, v in [
            ("Analyst", mode), ("Frames indexed", f"{stats['frames']:,}"), ("Patrol sorties", stats["missions"]),
            ("Alert rules", rule_count() or "-"), ("Alerts raised", f"{len(alerts)} ({n_crit} critical)"),
            ("Real-video runs", len(video_reports)), ("Index file", Path(db).name)]), unsafe_allow_html=True)
    st.markdown('<div class="nw-side-h">3D controls</div><div class="nw-hint">Drag to pan · right-drag or ctrl-drag '
                'to rotate and tilt · scroll to zoom · hover anything for details.</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------------ header
st.markdown(f"""
<div class="nw-hero">
  <div class="brand">{LOGO_SVG.read_text()}
  <div>
  <div class="eyebrow">Project Nightwing · security analyst</div>
  <h1>{esc(prop.name)}</h1>
  <div class="sub">Footage {span[0]:%d %b %H:%M} → {span[1]:%d %b %H:%M} · {stats['missions']} sorties ·
    {stats['frames']:,} frames · index <code>{esc(Path(db).name)}</code></div>
  </div></div>
  <div class="status">
    <span class="nw-pill"><i class="nw-dot {'live' if n_crit else ''}" style="background:{'#d03b3b' if n_crit else '#0ca30c'}"></i>{n_crit} critical alert{'s' if n_crit != 1 else ''}</span>
    <span class="nw-pill"><i class="nw-dot" style="background:#3987e5"></i>analyst · {esc(mode)}</span>
  </div>
</div>""", unsafe_allow_html=True)

TABS = [("overview", "Overview", ":material/space_dashboard:"), ("replay", "3D replay", ":material/view_in_ar:"),
        ("search", "Search", ":material/manage_search:"), ("analyst", "Analyst", ":material/forum:"),
        ("video", "Real video", ":material/videocam:"), ("safety", "Flight safety", ":material/flight:")]
TAB_LABELS = [f"{icon} {name}" for _, name, icon in TABS]
# ?tab=replay (or analyst, video, safety, ...) opens a specific tab: handy for links and recordings
_want = str(st.query_params.get("tab", "")).lower().strip()
_default = next((lab for (key, name, _), lab in zip(TABS, TAB_LABELS, strict=True) if _want and (_want in key or _want in name.lower())),
                None)
tabs = st.tabs(TAB_LABELS, default=_default)

# -------------------------------------------------------------------- overview
with tabs[0]:
    n_veh = sum(e["object_class"] == "vehicle" for e in ents)
    n_ppl = sum(e["object_class"] == "person" for e in ents)
    kpi_grid([("Frames indexed", f"{stats['frames']:,}", "every frame searchable"),
              ("Sorties", stats["missions"], "patrol flights", "#7cb4f5"),
              ("Vehicles", n_veh, "confirmed, de-duplicated", CLASS_COLORS["vehicle"]),
              ("People", n_ppl, "confirmed, de-duplicated", CLASS_COLORS["person"]),
              ("Alerts", len(alerts), f"{n_crit} critical", SEVERITY_COLORS["critical"] if n_crit else "#0ca30c")])
    st.markdown(f'<div class="nw-summary"><b>Summary of the footage</b>{esc(summarizer.one_sentence(tk))}</div>',
                unsafe_allow_html=True)

    left, right = st.columns([3, 2], gap="large")
    with left:
        section("Where activity happened", "column height = distinct people and vehicles seen per zone")
        act = query_df(db, "SELECT zone, COUNT(DISTINCT entity_id) AS n FROM detections "
                           "WHERE entity_id IS NOT NULL AND object_class != 'animal' AND ts >= ? GROUP BY zone",
                       (ts_str(span[0]),))
        by_zone = dict(zip(act["zone"], act["n"], strict=True)) if not act.empty else {}
        worst: dict[str, str] = {}
        for a in alerts:
            if a["zone"] and (a["zone"] not in worst or a["severity_rank"] > SEVERITY_RANK[worst[a["zone"]]]):
                worst[a["zone"]] = a["severity"]
        layers = scene3d.site_layers(prop, zone_alpha=0.55) + scene3d.activity_layers(prop, by_zone, worst)
        st.pydeck_chart(scene3d.deck(layers, prop, zoom=17.85, pitch=50, bearing=-28), height=520)
        legend([("activity", "#3987e5"), ("worst alert: critical", SEVERITY_COLORS["critical"]),
                ("high", SEVERITY_COLORS["high"]), ("medium", SEVERITY_COLORS["medium"]),
                ("low", SEVERITY_COLORS["low"])])
    with right:
        section("Alert feed", f"{len(alerts)} alerts")
        order = st.segmented_control("Order", ["Most severe first", "By time"], default="Most severe first",
                                     label_visibility="collapsed")
        feed = alerts if order == "By time" else sorted(alerts, key=lambda a: (-a["severity_rank"], a["ts"]))
        alert_feed(feed, height=500)

    section("Activity by hour", "distinct entities seen in each hour of the day")
    det = query_df(db, "SELECT substr(ts, 1, 13) AS hour, object_class, COUNT(DISTINCT entity_id) AS n "
                       "FROM detections WHERE entity_id IS NOT NULL AND ts >= ? GROUP BY 1, 2", (ts_str(span[0]),))
    if not det.empty:
        det["cls"] = det["object_class"].where(det["object_class"].isin(["vehicle", "person"]), "other")
        det = det.groupby(["hour", "cls"], as_index=False)["n"].sum()
        det["hour"] = pd.to_datetime(det["hour"] + ":00")
        chart = alt.Chart(det).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, width=16).encode(
            x=alt.X("hour:T", title=None, axis=alt.Axis(format="%H:%M", grid=False, labelColor="#94a0b0",
                                                        tickColor="#2e3a4c", domainColor="#2e3a4c")),
            y=alt.Y("n:Q", title="distinct entities", axis=alt.Axis(gridColor="#1d2430", labelColor="#94a0b0",
                                                                     titleColor="#94a0b0", domain=False)),
            color=alt.Color("cls:N", scale=alt.Scale(domain=list(CLASS_COLORS), range=list(CLASS_COLORS.values())),
                            legend=alt.Legend(title=None, orient="top", labelColor="#cfd6df")),
            order=alt.Order("cls:N"),
            tooltip=[alt.Tooltip("hour:T", format="%H:%M", title="hour"), alt.Tooltip("cls:N", title="class"),
                     alt.Tooltip("n:Q", title="entities")],
        ).properties(height=230).configure_view(strokeWidth=0).configure(background="transparent")
        st.altair_chart(chart, width="stretch")

# ---------------------------------------------------------------------- replay
with tabs[1]:
    hours = int((span[1] - span[0]).total_seconds() // 3600) + 1
    c1, c2, c3 = st.columns([4, 1.2, 1.2])
    # a slider needs at least two positions, and a new index may hold less than an hour
    h0 = c1.slider("Window start (hours into the footage)", 0, hours - 1, hours - 1 if live else min(18, hours - 1),
                   help=None if live else "18 h in = midnight on the scripted day: the loitering incident.") if hours > 1 else 0
    dur = c2.selectbox("Window", [15, 30, 60, 120], index=1, format_func=lambda m: f"{m} min")
    view = c3.segmented_control("View", ["3D", "2D"], default="3D") or "3D"
    w0 = span[0] + timedelta(hours=h0)
    w1 = w0 + timedelta(minutes=dur)
    a0, a1 = f"{w0:%Y-%m-%d %H:%M:%S}", f"{w1:%Y-%m-%d %H:%M:%S}"
    tel = query_df(db, "SELECT ts, mission_id, mode, x_m, y_m, alt_m, heading_deg, gimbal_pitch_deg, battery_pct "
                       "FROM telemetry WHERE ts >= ? AND ts < ? AND mode != 'docked'", (a0, a1))
    if not tel.empty:
        tel["ts"] = pd.to_datetime(tel["ts"])
    # start the playhead somewhere the drone is actually flying
    default_play = tel["ts"].iloc[len(tel) // 2].to_pydatetime().replace(second=0) if not tel.empty else w0
    play = st.slider("Playhead (drone position)", min_value=w0, max_value=w1, value=max(w0, min(default_play, w1)),
                     step=timedelta(seconds=30), format="HH:mm:ss")
    dets = query_df(db, "SELECT ts, object_class, label, zone, action, frame_id FROM detections "
                        "WHERE ts >= ? AND ts < ? AND entity_id IS NOT NULL", (a0, a1))
    win_alerts = tk.search.alerts(start=w0, end=w1)

    left, right = st.columns([3, 2], gap="large")
    with left:
        if view == "3D":
            layers = (scene3d.site_layers(prop) + scene3d.flight_layers(prop, tel, pd.Timestamp(play))
                      + scene3d.detection_layers(prop, dets, win_alerts))
            st.pydeck_chart(scene3d.deck(layers, prop, zoom=18.0), height=600)
            legend([("drone path (true altitude)", "#ffffff"), ("camera line of sight", "#7dd3fc"),
                    ("vehicle", CLASS_COLORS["vehicle"]), ("person", CLASS_COLORS["person"]),
                    ("other", CLASS_COLORS["other"]), ("alert beacon", SEVERITY_COLORS["critical"])])
            st.markdown('<div class="nw-hint">Each cyan line is where the camera was pointing during a hover: the '
                        'geo-projection that places detections in a zone even when the caption names none.</div>',
                        unsafe_allow_html=True)
        else:
            zones = pd.DataFrame([{"zone": z.name, "x": min(p[0] for p in z.polygon), "x2": max(p[0] for p in z.polygon),
                                   "y": min(p[1] for p in z.polygon), "y2": max(p[1] for p in z.polygon),
                                   "cx": z.centroid[0], "cy": z.centroid[1], "kind": z.kind} for z in prop.zones.values()])
            base = alt.Chart(zones).mark_rect(fill="#9a9893", fillOpacity=0.14, stroke="#9a9893", strokeOpacity=0.6).encode(
                x=alt.X("x:Q", scale=alt.Scale(domain=[-60, 75]), title="east (m)"), x2="x2",
                y=alt.Y("y:Q", scale=alt.Scale(domain=[-65, 60]), title="north (m)"), y2="y2", tooltip=["zone", "kind"])
            layers2 = [base, alt.Chart(zones).mark_text(fontSize=11, opacity=0.8, color="#cfd6df").encode(
                x="cx:Q", y="cy:Q", text="zone")]
            if not tel.empty:
                layers2.append(alt.Chart(tel.assign(t=tel["ts"].astype(str))).mark_line(strokeWidth=2, color="#e6e8eb",
                               opacity=0.6).encode(x="x_m:Q", y="y_m:Q", order="t:N"))
            if not dets.empty:
                cent = {z.key: z.centroid for z in prop.zones.values()}
                rng = random.Random(0)
                d2 = dets[dets["zone"].isin(cent)].copy()
                d2["x"] = d2["zone"].map(lambda z: cent[z][0] + rng.uniform(-6, 6))
                d2["y"] = d2["zone"].map(lambda z: cent[z][1] + rng.uniform(-4, 4))
                d2["cls"] = d2["object_class"].where(d2["object_class"].isin(["vehicle", "person"]), "other")
                layers2.append(alt.Chart(d2).mark_point(filled=True, size=90, stroke="#0e1116", strokeWidth=1.5).encode(
                    x="x:Q", y="y:Q", shape=alt.Shape("cls:N", legend=None),
                    color=alt.Color("cls:N", scale=alt.Scale(domain=list(CLASS_COLORS), range=list(CLASS_COLORS.values())),
                                    legend=alt.Legend(title=None, orient="top")),
                    tooltip=["ts", "label", "action", "frame_id"]))
            st.altair_chart(alt.layer(*layers2).properties(height=600).configure_view(strokeWidth=0)
                            .configure(background="transparent"), width="stretch")
    with right:
        section(f"{w0:%H:%M} → {w1:%H:%M}", f"{len(win_alerts)} alert{'s' if len(win_alerts) != 1 else ''} in this window")
        if win_alerts:
            alert_feed(win_alerts, with_rec=False, height=260)
        else:
            st.markdown('<div class="nw-empty">No alerts in this window.'
                        + ('' if live else ' Try 18 h in: midnight, when the loitering incident happens.')
                        + '</div>', unsafe_allow_html=True)
        section("Frames", "newest first")
        only_active = st.toggle("Only frames with objects", value=True)
        frames = idx.query("SELECT frame_id, ts, description, n_objects FROM frames WHERE ts >= ? AND ts < ? "
                           "ORDER BY ts DESC LIMIT 300", (a0, a1))
        shown = [f for f in frames if f["n_objects"] or not only_active]
        st.dataframe(pd.DataFrame([{"time": f["ts"][11:19], "frame": f["frame_id"],
                                    "caption": f["description"].split(": ", 1)[-1]} for f in shown]),
                     hide_index=True, width="stretch", height=330,
                     column_config={"time": st.column_config.TextColumn(width="small"),
                                    "frame": st.column_config.NumberColumn(width="small", format="%d"),
                                    "caption": st.column_config.TextColumn(width="large")})

# ---------------------------------------------------------------------- search
SEARCH_EXAMPLES = ["show all truck events", "people at the main gate after 10pm", "critical alerts", "smoke",
                   "blue F150", "plate MH14"]


def _use_example() -> None:
    pick = st.session_state.get("nw_q_pick")
    if pick:
        st.session_state.nw_q = pick


with tabs[2]:
    st.session_state.setdefault("nw_q", SEARCH_EXAMPLES[0])
    q = st.text_input("Search the footage in plain English", key="nw_q", placeholder="e.g. red car near the garage",
                      help="Objects, colours, makes, places and times are parsed into structured filters; anything "
                           "else falls back to full-text search (BM25) over every frame caption.")
    st.pills("Examples", SEARCH_EXAMPLES, key="nw_q_pick", on_change=_use_example, label_visibility="collapsed")
    if q.strip():
        pq, res = tk.search.natural(q)
        st.markdown(f'<div class="nw-hint">Interpreted as <b>{esc(pq.intent)}</b> · {esc(pq.filter.describe())}'
                    + (f" · text: {esc(pq.text)}" if pq.text else "") + "</div>", unsafe_allow_html=True)
        if pq.intent == "alerts":
            chips([("alerts", len(res))])
            alert_feed(res)
        elif pq.intent == "fulltext":
            chips([("matching frames", len(res))])
            if res:
                st.dataframe(pd.DataFrame(res), hide_index=True, width="stretch")
            else:
                st.markdown('<div class="nw-empty">No frames match.</div>', unsafe_allow_html=True)
        else:
            chips([("sightings", len(res)), ("distinct entities", len({s.entity_id for s in res})),
                   ("frames", sum(s.frames for s in res))])
            if res:
                st.dataframe(pd.DataFrame([{"start": s.start.strftime("%H:%M:%S"), "end": s.end.strftime("%H:%M:%S"),
                                            "entity": s.entity_id, "label": s.label,
                                            "route": " → ".join(prop.zone_name(z) for z in s.zones),
                                            "actions": ", ".join(s.actions), "frames": s.frames,
                                            "first frame": s.frame_ids[0]} for s in res]),
                             hide_index=True, width="stretch")
            else:
                st.markdown('<div class="nw-empty">No sightings match. Try a broader query, e.g. just “truck” or '
                            '“person”.</div>', unsafe_allow_html=True)

    # CLIP text-to-image search: on this index if it has embeddings, else on the real-video index
    sem_db = db if idx.count("embeddings") else next(
        (str(p) for p in [DATA_DIR / "video.db"] if p.exists()), None)
    if sem_db:
        section("Semantic search over real drone frames", f"CLIP image embeddings · {Path(sem_db).name}")
        with st.form("nw_sem", border=False):
            fc1, fc2 = st.columns([5, 1], vertical_alignment="bottom")
            sq = fc1.text_input("Describe what you are looking for", "autumn trees with orange leaves")
            go = fc2.form_submit_button("Search frames", icon=":material/image_search:", width="stretch")
        if go and sq.strip():
            st.session_state.nw_sem_query = (sem_db, sq.strip())
        if st.session_state.get("nw_sem_query"):
            sdb, sq_run = st.session_state.nw_sem_query
            try:
                hits = semantic_hits(sdb, sq_run)
            except Exception as exc:  # noqa: BLE001 - CLIP missing or failed to load
                hits = []
                st.warning(f"Semantic search is unavailable here ({type(exc).__name__}).")
            for row in range(0, len(hits), 3):
                cols = st.columns(3)
                for col, h in zip(cols, hits[row:row + 3], strict=False):
                    with col, st.container(border=True):
                        if h.get("image_path") and resolve(h["image_path"]).exists():
                            st.image(str(resolve(h["image_path"])), width="stretch")
                        st.markdown(f'<div class="nw-kf"><b>score {h["score"]:.3f}</b> · frame #{h["frame_id"]}</div>'
                                    f'<div class="nw-cap">{esc(h["description"].split(": ", 1)[-1][:160])}</div>',
                                    unsafe_allow_html=True)
        else:
            st.markdown('<div class="nw-hint">Runs CLIP locally; the first search loads the model (a few seconds).</div>',
                        unsafe_allow_html=True)

# --------------------------------------------------------------------- analyst
with tabs[3]:
    hc1, hc2 = st.columns([5, 1], vertical_alignment="center")
    hc1.markdown(f'<div class="nw-hint" style="margin:0">Answering with <b>{esc(analyst.mode)}</b>. Follow-up '
                 'questions keep their context; every time and frame number in an answer is checked against the '
                 'evidence the tools returned.</div>', unsafe_allow_html=True)
    if hc2.button("New chat", icon=":material/refresh:", width="stretch"):
        st.session_state.chat = []
        st.session_state.nw_thread += 1
        st.rerun()
    if "chat" not in st.session_state:
        st.session_state.chat = []
    examples = ["What objects were in the video?", "How many times did the blue Ford F150 enter?",
                "When was the second time?", "Summarize the night", "What should I do first?"]
    clicked = None
    with st.container(horizontal=True, gap="small"):
        for i, e in enumerate(examples):
            if st.button(e, key=f"nw_ex{i}", width="content"):
                clicked = e
    # history (and the answer being generated) sit above the input box, in conversation order
    history = st.container()
    prompt = st.chat_input("Ask about the footage") or clicked
    with history:
        if not st.session_state.chat and not prompt:
            st.markdown('<div class="nw-empty" style="margin-top:8px">Ask anything about the footage: what was seen, '
                        'when, how often, what to do next. The model gets a bounded situation brief and fetches '
                        'everything else from the frame index through tools.</div>', unsafe_allow_html=True)
        for role, text, meta in st.session_state.chat:
            with st.chat_message(role, avatar=str(LOGO_PNG) if role == "assistant" else ":material/person:"):
                st.markdown(text)
                if meta:
                    st.caption(meta)
        if prompt:
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(prompt)
            with st.chat_message("assistant", avatar=str(LOGO_PNG)), st.spinner("Checking the footage..."):
                try:
                    ans = analyst.ask(prompt, thread_id=f"ui-{db}-{st.session_state.nw_thread}")
                    meta = f"{ans.mode} · tools: {', '.join(ans.tool_calls) or 'none'} · {ans.elapsed_s:.1f}s"
                    meta += (f" · ⚠️ unverified citations {ans.unverified_refs}" if ans.unverified_refs
                             else (" · grounded ✓" if ans.mode != "offline" else ""))
                    text = ans.text
                except Exception as exc:  # noqa: BLE001 - keep the chat usable
                    text, meta = f"Sorry, that question failed ({type(exc).__name__}). Please try again.", ""
                st.markdown(text)
                if meta:
                    st.caption(meta)
            st.session_state.chat += [("user", prompt, ""), ("assistant", text, meta)]
    with st.expander("Situation brief the model receives (bounded context)"):
        st.code(tk.situation_brief(), language=None)

# ------------------------------------------------------------------ real video
with tabs[4]:
    if not video_reports:
        st.markdown('<div class="nw-empty">No real-video runs yet. Try <code>nightwing ingest-video '
                    'data/videos/oak_park_residential.webm --vlm ollama</code>.</div>', unsafe_allow_html=True)
    else:
        first = next((i for i, r in enumerate(video_reports) if r.parent.name.endswith("_ollama")), 0)
        pick = st.selectbox("VLM run", video_reports, index=first,
                            format_func=lambda p: p.parent.name.replace("_ollama", " · qwen2.5-VL")
                            .replace("_blip", " · BLIP + CLIP").replace("_", " "))
        try:
            rep = json.loads(Path(pick).read_text())
            recs = rep["records"]
        except (OSError, ValueError, KeyError) as exc:
            st.error(f"Could not read {Path(pick).name}: {exc}")
            rep, recs = {}, []
        if not recs:
            st.markdown('<div class="nw-empty">This run has no keyframes.</div>', unsafe_allow_html=True)
        else:
            raw, kf = rep.get("raw_frames", 0), rep.get("keyframes", len(recs))
            saved = 100 * (1 - kf / max(raw, 1))
            n_bad = sum(clean_caption(r.get("caption", "")) is None for r in recs)
            kpi_grid([("Video length", f"{rep.get('duration_s', '?')} s", Path(rep.get("video", "?")).name),
                      ("Raw frames", f"{raw:,}", "at source frame rate", "#7cb4f5"),
                      ("Keyframes to VLM", kf, f"{saved:.1f}% fewer calls", "#199e70"),
                      ("VLM time / frame", f"{rep.get('vlm_seconds', 0) / max(kf, 1):.2f} s", rep.get("vlm", "?"),
                       "#fab219"),
                      ("Alerts", len(rep.get("alerts", [])), "from this clip",
                       SEVERITY_COLORS["high"] if rep.get("alerts") else "#0ca30c")])
            video_path = resolve(rep.get("video", ""))
            vleft, vright = st.columns([3, 2], gap="large")
            with vleft:
                if video_path.exists() and video_path.is_file():
                    st.video(str(video_path), format="video/webm" if video_path.suffix == ".webm" else "video/mp4",
                             start_time=int(st.session_state.get(f"nw_seek:{pick}", 0)),
                             subtitles={"VLM captions": captions_vtt(recs, "caption"),
                                        "Parsed detections": captions_vtt(recs, "detections")})
                    st.markdown('<div class="nw-hint">Subtitles show the VLM\'s own caption for each keyframe in time '
                                'with the footage; switch the track (⋮ → Captions, or CC) to see the detections '
                                'parsed from it.</div>', unsafe_allow_html=True)
                else:
                    st.info(f"The source clip `{rep.get('video')}` is not on this machine. Run "
                            "`bash scripts/fetch_sample_videos.sh` to fetch it; the keyframes below still show "
                            "what the VLM saw.")
            with vright:
                labels = [f"{r['t_s']:5.1f} s · frame #{r['frame_id']}" for r in recs]
                pc1, pc2 = st.columns([1, 1], vertical_alignment="bottom")
                pick_i = pc1.selectbox("Jump to keyframe", range(len(recs)), format_func=lambda i: labels[i])
                if pc2.button("Play from here", icon=":material/play_arrow:", width="stretch",
                              disabled=not video_path.exists()):
                    st.session_state[f"nw_seek:{pick}"] = recs[pick_i]["t_s"]
                    st.rerun()
                with st.container(border=True):
                    keyframe_card(recs[pick_i], big=True)

            section("All keyframes sent to the VLM", f"{len(recs)} keyframes"
                    + (f" · {n_bad} with malformed VLM output, nothing logged" if n_bad else ""))
            for row in range(0, min(len(recs), 60), 3):
                cols = st.columns(3)
                for col, r in zip(cols, recs[row:row + 3], strict=False):
                    with col, st.container(border=True):
                        keyframe_card(r)
            if len(recs) > 60:
                st.caption(f"Showing the first 60 of {len(recs)} keyframes.")

# --------------------------------------------------------------- flight safety
with tabs[5]:
    tel = query_df(db, "SELECT ts, mission_id, x_m, y_m, alt_m, battery_pct, wind_mps, gps_sats, link_quality "
                       "FROM telemetry WHERE mode != 'docked' AND ts >= ?", (ts_str(span[0]),))
    if tel.empty:
        st.markdown('<div class="nw-empty">No flight telemetry in this index.</div>', unsafe_allow_html=True)
    else:
        tel["ts"] = pd.to_datetime(tel["ts"])
        limits = prop.limits
        metrics = {  # short label -> (column, low, high, low-is-bad, limit, full title)
            "Battery": ("battery_pct", limits.min_battery_pct, 100.0, True, limits.min_battery_pct, "Battery (%)"),
            "Wind": ("wind_mps", 0.0, limits.max_wind_mps, False, limits.max_wind_mps, "Wind (m/s)"),
            "Link": ("link_quality", limits.min_link_quality, 1.0, True, limits.min_link_quality, "Link quality"),
            "GPS": ("gps_sats", limits.min_gps_sats, 14.0, True, limits.min_gps_sats, "GPS satellites"),
            "Altitude": ("alt_m", 0.0, limits.max_altitude_m, False, limits.max_altitude_m, "Altitude AGL (m)"),
        }
        safety = tk.search.alerts(category="safety")
        left, right = st.columns([3, 2], gap="large")
        with left:
            section("Every flight of the day", "coloured by how close each moment came to its limit")
            pick = st.segmented_control("Colour by", list(metrics), default="Battery",
                                        label_visibility="collapsed") or "Battery"
            field, lo, hi, bad_low, limit, title = metrics[pick]
            sample = scene3d.downsample(tel, 9000)
            layers = scene3d.site_layers(prop, label=False, zone_alpha=0.45) + scene3d.metric_path_layers(
                prop, sample, field, lo, hi, bad_low)
            st.pydeck_chart(scene3d.deck(layers, prop, zoom=17.85, pitch=55, bearing=-32), height=520)
            legend([("comfortably within limits", "#3987e5"), ("approaching the limit", "#a0a0a0"),
                    ("at or past the limit", "#d03b3b")])
        with right:
            section("Safety alerts", f"{len(safety)} from telemetry rules")
            alert_feed(safety, height=560)
        section(f"{title} over the day", f"dashed line = limit ({limit:g})")
        series = scene3d.downsample(tel, 4000)
        line = alt.Chart(series).mark_line(strokeWidth=1.5, color="#3987e5").encode(
            x=alt.X("ts:T", title=None, axis=alt.Axis(format="%H:%M", labelColor="#94a0b0", grid=False,
                                                      domainColor="#2e3a4c", tickColor="#2e3a4c")),
            y=alt.Y(f"{field}:Q", title=title, axis=alt.Axis(gridColor="#1d2430", labelColor="#94a0b0",
                                                             titleColor="#94a0b0", domain=False)),
            tooltip=[alt.Tooltip("ts:T", format="%H:%M:%S", title="time"), alt.Tooltip(f"{field}:Q", title=title)])
        rule = alt.Chart(pd.DataFrame({"y": [limit]})).mark_rule(strokeDash=[4, 4], color="#d03b3b").encode(y="y:Q")
        st.altair_chart((line + rule).properties(height=200).configure_view(strokeWidth=0)
                        .configure(background="transparent"), width="stretch")

st.markdown('<div class="nw-foot"><span>Project Nightwing · drone security analyst agent</span>'
            '<span>Local-first: frames, index and the default models run on this machine.</span></div>',
            unsafe_allow_html=True)
