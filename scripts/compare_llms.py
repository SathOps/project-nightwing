"""Ask every available analyst backend the same questions and score the answers.

    python scripts/compare_llms.py                       # offline + ollama (+ gemini if GOOGLE_API_KEY is set)
    python scripts/compare_llms.py --providers offline,gemini

Each question lists facts a correct answer must contain; the score is the share
of those facts present. "grounded" means every HH:MM the model cited exists in
the tool output or brief it was given. Results: results/llm_comparison.{json,md}
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics

from nightwing.agent.analyst import SecurityAnalyst
from nightwing.agent.llm import make_chat_model
from nightwing.agent.toolkit import AnalystToolkit
from nightwing.config import DEFAULT_DB, RESULTS_DIR, load_dotenv
from nightwing.indexing.store import FrameIndex
from nightwing.site import PropertyMap

# (question, facts that must appear - each fact is a regex alternative list)
QUESTIONS: list[tuple[str, list[str]]] = [
    ("What objects were in the video?", [r"F150", r"Tesla", r"hoodie", r"Creta", r"smoke"]),
    ("How many times did the blue Ford F150 enter today?", [r"\b2\b|twice|two", r"08:01", r"17:30"]),
    ("When was the second time?", [r"17:30"]),
    ("Was there any after-hours activity at the main gate?", [r"hoodie|loiter", r"23:56|00:0[0-6]"]),
    ("What happened at the warehouse in the afternoon?", [r"smoke", r"16:02"]),
    ("Which alerts were critical?", [r"smoke", r"geofence", r"loiter", r"fence|climb"]),
    ("Should I be worried about the grey Hyundai Creta?", [r"watchlist|flagged|tailgat", r"14:30"]),
    ("What should I do first?", [r"fire|smoke|police|breach|intru"]),
    ("Summarize the night between 22:00 and 04:00.", [r"loiter|hoodie", r"climb|fence", r"03:30|SUV|Scorpio"]),
    ("Did the drone have any flight-safety problems?", [r"wind", r"battery", r"geofence", r"GPS|satellite"]),
]


def score(text: str, facts: list[str]) -> float:
    return sum(bool(re.search(f, text, re.I)) for f in facts) / len(facts)


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(DEFAULT_DB))
    default = ["offline", "ollama"] + (["gemini"] if os.environ.get("GOOGLE_API_KEY") else []) + \
              (["anthropic"] if os.environ.get("ANTHROPIC_API_KEY") else [])
    ap.add_argument("--providers", default=",".join(default))
    args = ap.parse_args()

    tk = AnalystToolkit(FrameIndex(args.db), PropertyMap.load())
    results: dict[str, dict] = {}
    for provider in args.providers.split(","):
        choice = make_chat_model(provider)
        if provider != "offline" and choice.chat is None:
            print(f"skip {provider}: {choice.reason}")
            continue
        analyst = SecurityAnalyst(tk, choice)
        rows = []
        for q, facts in QUESTIONS:
            ans = analyst.ask(q, thread_id=f"cmp-{provider}")
            rows.append({"question": q, "answer": ans.text, "score": round(score(ans.text, facts), 2),
                         "tools": ans.tool_calls, "latency_s": round(ans.elapsed_s, 2), "grounded": ans.grounded,
                         "mode": ans.mode})
            print(f"[{provider}] {rows[-1]['score']:.2f} {ans.elapsed_s:5.1f}s {q}")
        results[analyst.mode] = {
            "mean_score": round(statistics.mean(r["score"] for r in rows), 3),
            "grounded_rate": round(sum(r["grounded"] for r in rows) / len(rows), 3),
            "median_latency_s": round(statistics.median(r["latency_s"] for r in rows), 2),
            "rows": rows,
        }

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "llm_comparison.json").write_text(json.dumps(results, indent=2))
    md = ["| backend | answer score | grounded | median latency |", "|---|---|---|---|"]
    md += [f"| {k} | {v['mean_score']:.2f} | {v['grounded_rate']:.0%} | {v['median_latency_s']} s |" for k, v in results.items()]
    md.append("")
    for k, v in results.items():
        md.append(f"### {k}\n")
        for r in v["rows"]:
            md.append(f"**Q: {r['question']}** (score {r['score']}, {r['latency_s']} s, tools: {', '.join(r['tools']) or 'none'})\n")
            md.append("> " + r["answer"].replace("\n", "\n> ") + "\n")
    (RESULTS_DIR / "llm_comparison.md").write_text("\n".join(md))
    print("\n".join(md[:2 + len(results)]))


if __name__ == "__main__":
    main()
