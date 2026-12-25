"""Command-line interface.

    nightwing run                 simulate a 24 h patrol day and process it (live log + alerts)
    nightwing evaluate            score the pipeline against simulator ground truth
    nightwing query "..."         natural-language search over the frame index
    nightwing ask "..."           ask the analyst agent a question
    nightwing chat                interactive analyst session with follow-up memory
    nightwing summary             one-sentence summary + key events
    nightwing ingest-video FILE   run real footage through a VLM into the same index
    nightwing bench               scalability benchmark
    nightwing dashboard           launch the Streamlit dashboard
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .config import DEFAULT_DB, DEFAULT_SCENARIO, RESULTS_DIR, ROOT, load_dotenv

app = typer.Typer(add_completion=False, no_args_is_help=True, rich_markup_mode="rich",
                  help="Project Nightwing - drone security analyst agent.")
console = Console(highlight=False)
load_dotenv()

DbOpt = typer.Option(DEFAULT_DB, "--db", help="SQLite index path.")


def _prop():
    from .site import PropertyMap

    return PropertyMap.load()


def _toolkit(db: Path):
    from .agent.toolkit import AnalystToolkit
    from .indexing.store import FrameIndex

    if not Path(db).exists():
        console.print(f"[red]No index at {db}. Run `nightwing run` first.[/]")
        raise typer.Exit(1)
    return AnalystToolkit(FrameIndex(db), _prop())


# ------------------------------------------------------------------------- run
@app.command()
def run(
    scenario: Path = typer.Option(DEFAULT_SCENARIO, help="Scenario YAML."),
    db: Path = DbOpt,
    realtime: bool = typer.Option(False, help="Pace the replay against the clock."),
    speed: float = typer.Option(120.0, help="Replay speed-up when --realtime (120 = 2 h per minute)."),
    events: bool = typer.Option(True, help="Print sighting/arrival log lines, not only alerts."),
    jsonl: Path | None = typer.Option(None, help="Also write events and alerts to this JSONL file."),
) -> None:
    """Simulate the scenario and process it through the full pipeline."""
    from .indexing.store import FrameIndex
    from .pipeline.runner import Pipeline
    from .pipeline.sinks import ConsoleSink, JsonlSink
    from .simulation.scenario import Scenario
    from .simulation.simulator import Simulator

    prop = _prop()
    sc = Scenario.load(scenario)
    sinks = [ConsoleSink(console, show_events=events)]
    if jsonl:
        sinks.append(JsonlSink(jsonl))
    index = FrameIndex(db, reset=True)
    index.set_meta("day_start", sc.start.isoformat())
    console.print(Panel.fit(f"[bold]{sc.name}[/]  {sc.description}\n{sc.start:%Y-%m-%d %H:%M} -> {sc.end:%Y-%m-%d %H:%M}, "
                            f"{len(sc.missions)} planned sorties, {len(sc.actors)} scripted actors",
                            title="Nightwing", border_style="cyan"))
    pipe = Pipeline(prop, index, sinks=sinks)
    stats = pipe.run(Simulator(sc, prop).stream(), realtime=realtime, speed=speed)
    s = stats.summary()
    t = Table(title="Run summary", show_header=False, box=None)
    for k, v in s.items():
        t.add_row(k.replace("_", " "), str(v))
    console.print(t)
    console.print(f"Index written to [bold]{db}[/] ({index.count('frames')} frames, {index.count('detections')} detections).")


# -------------------------------------------------------------------- evaluate
@app.command()
def evaluate(
    scenario: Path = typer.Option(DEFAULT_SCENARIO),
    seeds: int = typer.Option(1, help="Repeat with this many random seeds (noise is re-drawn each time)."),
    noise: float = typer.Option(1.0, help="Multiply every caption-noise rate by this factor (stress test)."),
    zone_omit: float | None = typer.Option(None, help="Override the share of captions with no location (1.0 = geo-projection only)."),
    out: Path | None = typer.Option(None, help="Write the metrics JSON here."),
) -> None:
    """Score detection, zoning, entity resolution and alerts against ground truth."""
    from .evaluation import run_evaluation

    results = run_evaluation(scenario, seeds=seeds, noise=noise, zone_omit=zone_omit)
    agg = results["aggregate"]
    t = Table(title=f"Evaluation ({seeds} seed(s), noise x{noise})")
    t.add_column("metric")
    t.add_column("mean", justify="right")
    t.add_column("worst seed", justify="right")
    for k, (mean, lo) in agg.items():
        t.add_row(k, f"{mean:.3f}", f"{lo:.3f}")
    console.print(t)
    misses = results["runs"][0]["alerts"]["misses"]
    extra = results["runs"][0]["alerts"]["unexpected"]
    if misses:
        console.print(f"[yellow]Missed alerts (seed 1):[/] {misses}")
    if extra:
        console.print(f"[yellow]Unexpected alerts (seed 1):[/] {[e['message'] for e in extra]}")
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2, default=str))
        console.print(f"Saved {out}")


# ----------------------------------------------------------------------- query
@app.command()
def query(text: str, db: Path = DbOpt) -> None:
    """Natural-language search, e.g. "show all truck events" or "people at the gate after 10pm"."""
    tk = _toolkit(db)
    console.print(tk.search_footage(text), markup=False)


@app.command()
def semantic(text: str, db: Path = DbOpt, k: int = 8, images_only: bool = typer.Option(False)) -> None:
    """CLIP semantic search (text-to-image on real footage, text-to-caption on simulated)."""
    from .indexing.semantic import SemanticIndex

    tk = _toolkit(db)
    sem = SemanticIndex(tk.index)
    if tk.index.count("embeddings") == 0:
        console.print("Embedding captions with CLIP (first time only)...")
        sem.embed_captions()
    for r in sem.search(text, k=k, image_only=images_only):
        console.print(f"{r['score']:.3f}  #{r['frame_id']} {r['ts'][11:19]}  {r['description'][:110]}"
                      + (f"  {r['image_path']}" if r["image_path"] else ""), markup=False)


@app.command()
def alerts(db: Path = DbOpt, severity: str = typer.Option("info", help="Minimum severity.")) -> None:
    """List alerts from the index."""
    console.print(_toolkit(db).list_alerts(severity), markup=False)


@app.command()
def brief(db: Path = DbOpt, budget: int = typer.Option(1200, help="Token budget for the brief.")) -> None:
    """Show the bounded situation brief the agent receives (context management)."""
    from .agent.memory import approx_tokens

    text = _toolkit(db).situation_brief(budget)
    console.print(Panel(Text(text), title=f"Situation brief (~{approx_tokens(text)} tokens, budget {budget})"))


# ------------------------------------------------------------------------ agent
def _analyst(db: Path, llm: str | None, model: str | None):
    from .agent.analyst import SecurityAnalyst
    from .agent.llm import make_chat_model

    choice = make_chat_model(llm, model)
    if choice.chat is None:
        console.print(f"[dim]LLM unavailable ({choice.reason}); using the offline analyst.[/]")
    return SecurityAnalyst(_toolkit(db), choice)


def _print_answer(ans) -> None:
    meta = f"{ans.mode} | tools: {', '.join(ans.tool_calls) or 'none'} | {ans.elapsed_s:.1f}s"
    if ans.unverified_refs:
        meta += f" | [yellow]unverified citations: {', '.join(ans.unverified_refs)}[/]"
    elif ans.mode != "offline":
        meta += " | grounded"
    console.print(Panel(Text(ans.text), subtitle=meta, border_style="green"))


@app.command()
def ask(question: str, db: Path = DbOpt, llm: str | None = typer.Option(None, help="ollama | gemini | anthropic | offline"),
        model: str | None = None) -> None:
    """Ask the analyst one question."""
    _print_answer(_analyst(db, llm, model).ask(question))


@app.command()
def chat(db: Path = DbOpt, llm: str | None = typer.Option(None), model: str | None = None) -> None:
    """Interactive session. Follow-up questions keep their context. Type 'exit' to quit."""
    analyst = _analyst(db, llm, model)
    console.print(f"[bold cyan]Nightwing analyst[/] ({analyst.mode}). Ask about the footage; 'exit' to quit.")
    while True:
        try:
            q = console.input("[bold]> [/]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("exit", "quit", "q"):
            break
        if q:
            _print_answer(analyst.ask(q, thread_id="cli"))


@app.command()
def summary(db: Path = DbOpt, llm: str | None = typer.Option(None), model: str | None = None) -> None:
    """One-sentence summary of the footage plus the key events."""
    from .agent import summarizer

    analyst = _analyst(db, llm, model)
    ans = analyst.summary()
    console.print(Panel(Text(ans.text), title="Summary", subtitle=ans.mode, border_style="cyan"))
    console.print("\n".join(f"  {e}" for e in summarizer.key_events(analyst.tk)), markup=False)


# ------------------------------------------------------------------------ video
@app.command("ingest-video")
def ingest_video_cmd(
    video: Path,
    db: Path = typer.Option(ROOT / "data" / "video.db", "--db"),
    vlm: str = typer.Option("ollama", help="blip | ollama | gemini | anthropic"),
    zone: str = typer.Option("parking", help="Zone the clip is assumed to look at when there is no .SRT telemetry."),
    start: str = typer.Option("2026-11-30T10:00:00", help="Wall-clock time of the first frame."),
    every: float = typer.Option(1.0, help="Sample period in seconds before keyframe selection."),
    min_change: int = typer.Option(20, help="dHash Hamming distance that counts as a new scene."),
    max_frames: int | None = typer.Option(None, help="Stop after this many keyframes."),
    reset: bool = typer.Option(False, help="Start a fresh index."),
    out: Path = typer.Option(RESULTS_DIR / "video", help="Where keyframes and report.json are written."),
) -> None:
    """Run a real video through keyframe selection and a VLM, into the index."""
    from .indexing.store import FrameIndex
    from .perception.vlm import make_vlm
    from .pipeline.sinks import ConsoleSink
    from .pipeline.video_ingest import ingest_video

    prop = _prop()
    index = FrameIndex(db, reset=reset)
    model = make_vlm(vlm)
    console.print(f"Ingesting [bold]{video}[/] with [bold]{model.name}[/] ...")

    def show(rec):
        console.print(Text(f"#{rec.frame_id} t={rec.t_s:6.1f}s Δ{rec.change:2d} {rec.latency_s:4.1f}s  ", style="dim")
                      + Text(rec.caption))
        for d in rec.detections:
            console.print(Text(f"           -> {d}", style="green"))

    rep = ingest_video(video, prop, index, model, datetime.fromisoformat(start), zone=zone, every_s=every,
                       min_change=min_change, max_frames=max_frames, sinks=[ConsoleSink(console)], on_record=show,
                       out_dir=out)
    console.print(f"\n{rep.keyframes} keyframes from {rep.raw_frames} raw frames "
                  f"({100 * (1 - rep.keyframes / max(rep.raw_frames, 1)):.1f}% fewer VLM calls), "
                  f"VLM time {rep.vlm_seconds}s. Report: {out / f'{video.stem}_{model.name}' / 'report.json'}")


@app.command("summarize-video")
def summarize_video(
    report: Path = typer.Argument(..., help="results/video/<clip>_<vlm>/report.json from ingest-video"),
    llm: str | None = typer.Option(None, help="ollama | gemini | anthropic | offline"),
) -> None:
    """One-sentence summary of a real clip from its keyframe captions."""
    from .agent.llm import make_chat_model
    from .agent.summarizer import clip_summary

    data = json.loads(Path(report).read_text())
    choice = make_chat_model(llm)
    text = clip_summary(data["records"], choice.chat)
    console.print(Panel(Text(text), title=Path(data["video"]).name, subtitle=choice.provider, border_style="cyan"))


# ------------------------------------------------------------------------ bench
@app.command()
def bench(
    frames: str = typer.Option("10000,50000,200000", help="Comma-separated frame counts."),
    out: Path = typer.Option(RESULTS_DIR / "benchmark.json"),
) -> None:
    """Scalability benchmark: ingest throughput, index size and query latency vs. footage length."""
    from .benchmark import run_benchmark

    rows = run_benchmark([int(x) for x in frames.split(",")], console=console)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    t = Table(title="Scalability (one column per footage length)")
    t.add_column("metric")
    for r in rows:
        t.add_column(f"{r['frames']:,} frames", justify="right")
    for key in rows[0]:
        if key != "frames":
            t.add_row(key.replace("_", " "), *(f"{r[key]:,}" if isinstance(r[key], int) else str(r[key]) for r in rows))
    console.print(t)
    console.print(f"Saved {out}")


@app.command()
def dashboard(db: Path = DbOpt, port: int = 8501) -> None:
    """Launch the Streamlit dashboard."""
    script = Path(__file__).parent / "dashboard" / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(script), "--server.port", str(port),
           "--server.headless", "true", "--", "--db", str(db)]
    console.print(" ".join(cmd))
    subprocess.run(cmd, check=False, cwd=ROOT)   # cwd=ROOT so .streamlit/config.toml (the theme) is picked up


if __name__ == "__main__":
    app()
