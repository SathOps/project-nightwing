"""Renders report/report_template.html with numbers from results/ and prints it to PDF.

    python report/build_pdf.py            # writes report/report.html and report/Nightwing_Report.pdf

Uses headless Google Chrome (or Chromium) for printing; mermaid diagrams render in the page.
"""

from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TEMPLATE = ROOT / "report" / "report_template.html"
OUT_HTML = ROOT / "report" / "report.html"
OUT_PDF = ROOT / "report" / "Nightwing_Report.pdf"


def esc(s: str) -> str:
    return html.escape(str(s))


def md_lite(text: str) -> str:
    """Just enough Markdown for model answers: **bold**, `code`, line breaks."""
    out = esc(text.strip())
    out = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    return out.replace("\n", "<br>")


def table(headers: list[str], rows: list[list], cls: str = "") -> str:
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def eval_table() -> str:
    agg = json.loads((RES / "eval_default.json").read_text())["aggregate"]
    names = {"detection_precision": "Detection precision", "detection_recall": "Detection recall",
             "detection_f1": "Detection F1", "zone_accuracy": "Zone accuracy", "entity_coverage": "Entity coverage",
             "entity_purity": "Entity purity", "entities_per_actor": "Entities per real actor",
             "alert_recall": "Alert recall", "alert_precision": "Alert precision", "alert_delay_s": "Alert delay (s)"}
    rows = [[names[k], f"{v[0]:.3f}" if k != "alert_delay_s" else f"{v[0]:.1f}",
             f"{v[1]:.3f}" if k != "alert_delay_s" else f"{v[1]:.1f}"] for k, v in agg.items()]
    return table(["Metric", "Mean (10 seeds)", "Worst seed"], rows, "num")


def noise_table() -> str:
    rows = []
    for n in range(5):
        p = RES / f"eval_noise_x{n}.json"
        if p.exists():
            a = json.loads(p.read_text())["aggregate"]
            rows.append([f"×{n}", f"{a['detection_f1'][0]:.3f}", f"{a['alert_recall'][0]:.2f}",
                         f"{a['alert_precision'][0]:.2f}", f"{a['entities_per_actor'][0]:.2f}"])
    geo = RES / "eval_geo_only.json"
    if geo.exists():
        a = json.loads(geo.read_text())["aggregate"]
        rows.append(["×1, no location words (geo only)", f"{a['detection_f1'][0]:.3f}", f"{a['alert_recall'][0]:.2f}",
                     f"{a['alert_precision'][0]:.2f}", f"{a['entities_per_actor'][0]:.2f}"])
    return table(["Caption noise", "Detection F1", "Alert recall", "Alert precision", "Entities / actor"], rows, "num")


def bench_table() -> str:
    rows = json.loads((RES / "benchmark.json").read_text())
    return table(["Footage", "Frames", "Ingest (fps)", "Index", "NL query", "Full-text", "Entity profile", "Brief"],
                 [[f"{r['footage_hours']} h", f"{r['frames']:,}", f"{r['ingest_fps']:,}", f"{r['index_mb']} MB",
                   f"{r['q_nl_trucks_ms']} ms", f"{r['q_fulltext_ms']} ms", f"{r['q_entity_profile_ms']} ms",
                   f"{r['brief_tokens']:,} tok"] for r in rows], "num keep")


def llm_section() -> str:
    p = RES / "llm_comparison.json"
    if not p.exists():
        return "<p><em>Run <code>python scripts/compare_llms.py</code> to populate this section.</em></p>"
    data = json.loads(p.read_text())
    v1p = RES / "llm_comparison_v1.json"
    v1 = json.loads(v1p.read_text()) if v1p.exists() else {}
    summary = table(["Analyst backend", "Score, first run", "Score, after fixes", "Grounded (after)", "Median latency"],
                    [[esc(k), f"{v1[k]['mean_score']:.2f}" if k in v1 else "-", f"{v['mean_score']:.2f}",
                      f"{v['grounded_rate']:.0%}", f"{v['median_latency_s']} s"] for k, v in data.items()], "num")
    # transcript of the LLM backend(s): pick the first non-offline backend
    llm_keys = [k for k in data if not k.startswith("offline")] or list(data)
    blocks = []
    for key in llm_keys[:2]:
        rows = data[key]["rows"]
        pick = [r for r in rows if r["question"] in (
            "How many times did the blue Ford F150 enter today?", "When was the second time?",
            "What should I do first?", "Summarize the night between 22:00 and 04:00.")]
        qa = "".join(
            f'<div class="qa"><div class="q">{esc(r["question"])}</div><div class="a">{md_lite(r["answer"])}</div>'
            f'<div class="meta">{esc(key)} · tools: {esc(", ".join(r["tools"]) or "none")} · {r["latency_s"]} s · '
            f'score {r["score"]:.2f}{" · grounded" if r["grounded"] else " · unverified citations"}</div></div>' for r in pick)
        blocks.append(qa)
    return summary + "".join(blocks)


def guard_table() -> str:
    sys.path.insert(0, str(ROOT / "src"))
    from nightwing.perception.perceiver import sanitize_vlm_objects

    def stats(rows):
        entries = rejected = echo = contra = empty = 0
        for r in rows:
            objs = r.get("objects") or []
            kept, why = sanitize_vlm_objects(objs, r.get("caption", ""))
            entries += len(objs)
            rejected += len(why)
            echo += why.count("schema echo")
            contra += why.count("contradicts caption")
            empty += why.count("empty claim")
        return [str(len(rows)), str(entries), str(echo), str(contra), str(empty), f"{rejected / max(entries, 1):.0%}"]

    rows = []
    ingest = []
    for n in ("glencoe_station_ollama", "oak_park_residential_ollama"):
        p = RES / "video" / n / "report.json"
        if p.exists():
            ingest += json.loads(p.read_text())["records"]
    if ingest:
        rows.append(["Prompt v1, full ingest of both clips"] + stats(ingest))
    ingest2 = []
    for n in ("glencoe_station_ollama", "oak_park_residential_ollama"):
        p = RES / "video_prompt_v2" / n / "report.json"
        if p.exists():
            ingest2 += json.loads(p.read_text())["records"]
    if ingest2:
        rows.append(["Prompt v2, full ingest of both clips"] + stats(ingest2))
    for label, name in (("Prompt v1, comparison frames", "vlm_comparison_prompt_v1.json"),
                        ("Prompt v2, same comparison frames", "vlm_comparison.json")):
        p = RES / name
        if p.exists():
            rows.append([label] + stats(json.loads(p.read_text())["rows"].get("ollama", [])))
    return table(["qwen2.5-VL run", "Frames", "Object entries", "Schema echo", "Contradicts caption",
                  "Empty claim", "Rejected"], rows, "num")


def guard_finding() -> str:
    """The conclusion about prompt v2, written from the numbers so it can never overclaim."""
    sys.path.insert(0, str(ROOT / "src"))
    from nightwing.perception.perceiver import sanitize_vlm_objects

    def load(base: Path) -> list[dict]:
        recs = []
        for n in ("glencoe_station_ollama", "oak_park_residential_ollama"):
            p = base / n / "report.json"
            if p.exists():
                recs += json.loads(p.read_text())["records"]
        return recs

    def count(recs):
        e = c = z = n = 0
        for r in recs:
            objs = r.get("objects") or []
            n += len(objs)
            _, why = sanitize_vlm_objects(objs, r.get("caption", ""))
            e += why.count("schema echo")
            c += why.count("contradicts caption")
            z += why.count("empty claim")
        return e, c, z, n, len(recs)

    v1 = load(RES / "video")
    v2 = load(RES / "video_prompt_v2")
    if v1 and v2 and len(v2) == len(v1):
        e1, c1, z1, n1, f1 = count(v1)
        e2, c2, z2, n2, f2 = count(v2)
        def ph(k: int) -> str:
            return f"{k} zero-count placeholder" + ("" if k == 1 else "s")

        if e2 + c2 < e1 + c1:
            verdict = ("so the revised prompt removed most of the malformed outputs"
                       + (", but traded them for more placeholders, which the guard also rejects" if z2 > z1 else ""))
        else:
            verdict = "so the revised prompt did not reduce the malformed outputs; the guard remains what keeps them out"
        return (f"<p>On the full footage ({f1} keyframes each), the first prompt produced {e1} schema echoes and "
                f"{c1} self-contradictions in {n1} object entries, plus {ph(z1)}; the revised prompt "
                f"produced {e2} and {c2} in {n2} entries, plus {ph(z2)}, {verdict}. On the 12-frame comparison "
                f"sample neither prompt produced echoes or contradictions at all, which is why the full re-run was "
                f"needed before drawing a conclusion.</p>")
    return ("<p>On the 12 comparison frames neither prompt produced schema echoes or contradictions (those appeared "
            "only in the larger ingest), and the revised prompt produced more zero-count placeholders (4 against 1). "
            "On this sample, then, the revised prompt is not a demonstrated improvement; the guard is what keeps "
            "malformed objects out. A full re-ingest with the revised prompt is the way to settle it.</p>")


def vlm_section() -> str:
    p = RES / "vlm_comparison.json"
    if not p.exists():
        return "<p><em>Run <code>python scripts/compare_vlms.py</code> to populate this section.</em></p>"
    data = json.loads(p.read_text())
    summ = data["summary"]
    names = list(data["rows"])
    stable = table(["VLM", "Median latency / frame", "Mean caption words", "Frames with structured objects"],
                   [[esc(n), f"{s['median_latency_s']} s", f"{s['mean_caption_words']}",
                     f"{s['frames_with_objects']} of {len(data['rows'][n])}"] for n, s in summ.items()], "num")
    n_frames = len(data["rows"][names[0]])
    picks = [0, n_frames // 2 - 1, n_frames // 2 + 1, n_frames - 1] if n_frames >= 4 else list(range(n_frames))
    cards = []
    for i in picks:
        img = Path(data["rows"][names[0]][i]["frame"])
        rel = Path("..") / (img.relative_to(ROOT) if img.is_absolute() else img)
        caps = "".join(f'<div class="cap"><b>{esc(n)}:</b> {esc(data["rows"][n][i]["caption"])}</div>' for n in names)
        cards.append(f'<div class="vcard"><img src="{rel}"><div>{caps}</div></div>')
    return stable + '<div class="vgrid">' + "".join(cards) + "</div>"


def ingest_numbers() -> dict[str, str]:
    out = {}
    for p in sorted((RES / "video").glob("*/report.json")):
        r = json.loads(p.read_text())
        out[p.parent.name] = f"{r['keyframes']} of {r['raw_frames']:,} frames"
    return out


def summary_sentence() -> str:
    sys.path.insert(0, str(ROOT / "src"))
    from nightwing.agent import summarizer
    from nightwing.agent.toolkit import AnalystToolkit
    from nightwing.indexing.store import FrameIndex
    from nightwing.site import PropertyMap

    tk = AnalystToolkit(FrameIndex(ROOT / "data" / "nightwing.db"), PropertyMap.load())
    return esc(summarizer.one_sentence(tk))


def vlm_ingest_examples() -> str:
    rows = []
    for name in ("glencoe_station_ollama", "oak_park_residential_ollama"):
        p = RES / "video" / name / "report.json"
        if not p.exists():
            continue
        recs = json.loads(p.read_text())["records"]
        clip = "Glencoe" if name.startswith("glencoe") else "Oak Park"
        for r in recs[1:: max(1, len(recs) // 3)][:3]:
            rows.append([f"{clip} #{r['frame_id']}", f"{r['t_s']:.0f}&nbsp;s", esc(r["caption"]),
                         esc("; ".join(r["detections"]) or "none")])
    if not rows:
        return ""
    return table(["Clip, frame", "t", "qwen2.5-VL caption", "Parsed detections (label, action, zone, confidence)"], rows)


def decorate(doc: str) -> tuple[str, list[tuple[int, str, str, str]]]:
    """Number and anchor the section headings, colour the log blocks, bold figure labels.

    Returns the HTML and the heading list (level, number, title, anchor) for the contents page."""
    heads: list[tuple[int, str, str, str]] = []

    def h2(m: re.Match) -> str:
        cls, num, title = m.group(1) or "", m.group(2), m.group(3)
        if num:
            anchor, no = f"s{num}", f"{int(num):02d}"
        else:
            anchor, no = "appendix", "A"
            title = title.replace("Appendix: ", "")
        heads.append((1, no, title, anchor))
        classes = " ".join(c for c in (cls, "major" if num == "1" else "") if c)
        return (f'<h2 id="{anchor}"' + (f' class="{classes}"' if classes else "") +
                f'><span class="no">{no}</span><span>{title}</span></h2>')

    def h3(m: re.Match) -> str:
        a, b, title = m.group(1), m.group(2), m.group(3)
        heads.append((2, f"{a}.{b}", title, f"s{a}-{b}"))
        return f'<h3 id="s{a}-{b}"><span class="no">{a}.{b}</span>{title}</h3>'

    doc = re.sub(r'<h2(?: class="([^"]*)")?(?: style="[^"]*")?>(?:(\d+)\. )?((?:Appendix: )?[^<]+)</h2>', h2, doc)
    doc = re.sub(r"<h3>(\d+)\.(\d+) ([^<]+)</h3>", h3, doc)
    heads.sort(key=lambda h: doc.index(f'id="{h[3]}"'))  # document order, sections and subsections interleaved

    def log_line(line: str) -> str:
        m = re.match(r"^(\d\d:\d\d:\d\d)(\s+)(LOG|ALERT)(\s+)(?:(CRITICAL|HIGH|MEDIUM|LOW)(\s+))?(.*)$", line)
        if m:
            ts, s1, kind, s2, sev, s3, rest = m.groups()
            out = f'<span class="ts">{ts}</span>{s1}<span class="{kind.lower()}">{kind}</span>{s2}'
            if sev:
                out += f'<span class="s-{sev.lower()}">{sev}</span>{s3}'
            return out + rest
        if line.lstrip().startswith("-&gt;"):
            return f'<span class="rec">{line}</span>'
        return re.sub(r"(\s{2,})(#.*)$", r'\1<span class="cm">\2</span>', line)

    doc = re.sub(r"<pre>(.*?)</pre>", lambda m: "<pre>" + "\n".join(log_line(x) for x in m.group(1).split("\n")) + "</pre>",
                 doc, flags=re.S)
    doc = re.sub(r"<figcaption>(Figure \d+\.)", r"<figcaption><b>\1</b>", doc)
    return doc, heads


def toc_html(heads: list[tuple[int, str, str, str]], pages: dict[str, int]) -> str:
    rows = []
    for level, no, title, anchor in heads:
        pg = pages.get(anchor, "")
        rows.append(f'<div class="l{level}"><a href="#{anchor}"><span class="no">{no}</span><span class="tt">{esc(title)}</span>'
                    f'<span class="fill"></span><span class="pg">{pg}</span></a></div>')
    return '<div class="toc">' + "".join(rows) + "</div>"


def print_pdf(chrome: str, html_path: Path, pdf_path: Path) -> None:
    base = [chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=20000",
            "--run-all-compositor-stages-before-draw", f"--print-to-pdf={pdf_path}"]
    r = subprocess.run(base + ["--generate-pdf-document-outline", html_path.as_uri()], capture_output=True)
    if r.returncode != 0:  # older Chrome without the outline flag
        subprocess.run(base + [html_path.as_uri()], check=True, capture_output=True)


def anchor_pages(pdf_path: Path, anchors: list[str]) -> dict[str, int]:
    """Page number of each heading, from the named destinations Chrome writes for link targets."""
    try:
        from pypdf import PdfReader
    except ImportError:
        return {}
    reader = PdfReader(str(pdf_path))
    out = {}
    for name, dest in reader.named_destinations.items():
        key = str(name).lstrip("/")
        if key in anchors:
            out[key] = reader.get_destination_page_number(dest) + 1
    return out


def build() -> None:
    tpl = TEMPLATE.read_text()
    ing = ingest_numbers()
    fills = {
        "EVAL_TABLE": eval_table(), "NOISE_TABLE": noise_table(), "BENCH_TABLE": bench_table(),
        "LLM_SECTION": llm_section(), "VLM_SECTION": vlm_section(), "SUMMARY_SENTENCE": summary_sentence(),
        "VLM_INGEST_EXAMPLES": vlm_ingest_examples(), "GUARD_TABLE": guard_table(), "GUARD_FINDING": guard_finding(),
        "KF_GLENCOE": ing.get("glencoe_station_blip", "n/a"), "KF_OAK": ing.get("oak_park_residential_blip", "n/a"),
        "QWEN_GLENCOE": ing.get("glencoe_station_ollama", "n/a"), "QWEN_OAK": ing.get("oak_park_residential_ollama", "n/a"),
    }
    out = tpl
    for k, v in fills.items():
        out = out.replace("{{" + k + "}}", v)
    out, heads = decorate(out)
    left = re.findall(r"\{\{[A-Z_]+\}\}", out.replace("{{TOC}}", ""))
    if left:
        print("unfilled placeholders:", left)
    chrome = next((c for c in ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                               shutil.which("google-chrome") or "", shutil.which("chromium") or ""] if c and Path(c).exists()), None)
    # pass 1 lays the document out with blank page numbers; pass 2 fills in where each heading landed
    OUT_HTML.write_text(out.replace("{{TOC}}", toc_html(heads, {})))
    if not chrome:
        print(f"Wrote {OUT_HTML}; no Chrome found, open it in a browser and print to PDF.")
        return
    print_pdf(chrome, OUT_HTML, OUT_PDF)
    pages = anchor_pages(OUT_PDF, [h[3] for h in heads])
    if pages:
        OUT_HTML.write_text(out.replace("{{TOC}}", toc_html(heads, pages)))
        print_pdf(chrome, OUT_HTML, OUT_PDF)
        moved = {k: v for k, v in anchor_pages(OUT_PDF, list(pages)).items() if v != pages[k]}
        if moved:
            print("warning: headings moved between passes:", moved)
    print(f"Wrote {OUT_HTML} and {OUT_PDF} ({len(pages)} of {len(heads)} headings paginated)")


if __name__ == "__main__":
    build()
