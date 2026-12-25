<p align="center"><img src="src/nightwing/dashboard/assets/nightwing_logo.svg" width="88" alt="Nightwing logo"></p>

<h1 align="center">Project Nightwing</h1>
<p align="center"><b>A drone security analyst agent</b><br>
real-time alerts · a frame-by-frame index · an analyst you can talk to · fully on-device by default</p>

<p align="center">
  <a href="https://github.com/SathOps/project-nightwing/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/SathOps/project-nightwing/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776AB">
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-2EA44F"></a>
  <img alt="Local first" src="https://img.shields.io/badge/LLM-local%20by%20default-0B5FFF">
</p>

<p align="center"><img src="report/figures/cover_hero.jpg" width="760" alt="3D replay of the midnight loitering incident: the drone's path, camera sight-lines and the alert beacon at the main gate"></p>

Nightwing watches the footage from a docked patrol drone so a person doesn't have to. It fuses flight telemetry with video, recognises vehicles, people and hazards, remembers who has been on the property and how often, raises real-time security and flight-safety alerts, indexes every frame for search, and gives the owner an analyst they can question in plain English.

```text
08:01:00  LOG    Blue Ford F150 first seen at main gate, 08:01.
08:31:40  LOG    Blue Ford F150 spotted at garage, 08:31.
16:02:52  ALERT  CRITICAL  Grey smoke detected at warehouse, 16:02.
           -> Call the fire service, keep the drone on station for situational awareness ...
17:30:12  ALERT  MEDIUM    Blue Ford F150 entered twice today (08:01, 17:30).
00:01:00  ALERT  HIGH      Person loitering at main gate, 00:01 (on scene 5 min).
02:33:32  ALERT  CRITICAL  Person climbing the east fence - possible intrusion, 02:33.
04:01:02  ALERT  HIGH      Drone battery at 22% (limit 25%), 04:01.
```

```text
$ nightwing query "show all truck events"
6 sighting(s) of 1 distinct entity(ies)
08:01-08:04  Blue Ford F150 (pickup truck) at main gate -> driveway  (2 frames, e.g. #365)
08:31        Blue Ford F150 (pickup truck) at garage                 (8 frames, e.g. #463)
09:01        Blue Ford F150 (pickup truck) at main gate              (1 frames, e.g. #541)
17:30        Blue Ford F150 (pickup truck) at main gate              (12 frames, e.g. #2025)
...

$ nightwing ask "How many times did the blue Ford F150 enter today?"
The blue Ford F150 entered the property 2 times today. The first entry was at 08:01 via the main
gate and exited at 09:01. The second entry was at 17:30, exiting at 18:31.
                                                       ollama:qwen2.5:7b | tools: entity_profile | grounded

$ nightwing ask "When was the second time?"          # follow-up in the same chat
The second time the blue Ford F150 entered the property was at 17:30.
```

## Contents

- [Quick start](#quick-start)
- [Run it as a service](#run-it-as-a-service)
- [Results at a glance](#results-at-a-glance)
- [What it does](#what-it-does)
- [Commands](#commands)
- [Architecture](#architecture)
- [Design decisions](#design-decisions)
- [The analyst and context management](#the-analyst-and-context-management)
- [Real footage and VLMs](#real-footage-and-vlms)
- [Dashboard](#dashboard)
- [Testing and evaluation](#testing-and-evaluation)
- [Configuration](#configuration)
- [Limitations and next steps](#limitations-and-next-steps)
- [Troubleshooting](#troubleshooting)
- [Built with AI assistance](#built-with-ai-assistance)
- [Licence, data and models](#licence-data-and-models)

More detail: [deployment](docs/DEPLOYMENT.md) · [architecture](docs/ARCHITECTURE.md) · [feature spec](docs/FEATURE_SPEC.md) · [testing and evaluation](docs/TESTING.md) · [technical report (PDF)](report/Nightwing_Report.pdf) · [contributing](CONTRIBUTING.md) · [changelog](CHANGELOG.md)

## Quick start

Python 3.11 or newer on macOS or Linux. The simulated day, the index, the tests and the dashboard need no GPU, API key or internet connection.

```bash
git clone https://github.com/SathOps/project-nightwing.git && cd project-nightwing
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[api,ui]"
```

```bash
nightwing run                                  # simulate 24 h of patrols and process them, ~2 s
nightwing query "show all truck events"
nightwing ask "What should I do first?"
nightwing chat                                 # follow-up questions keep their context
nightwing dashboard                            # http://localhost:8501
```

Optional extras: `gemini`, `anthropic` (hosted models), `vlm` (BLIP and CLIP, pulls in torch), `report`, `dev`, or `all`.

### Choosing the analyst's model

Without any model the analyst still answers, using a deterministic fallback over the same tools. For free-form answers pick one:

| Option | Setup | Notes |
|---|---|---|
| **Local (default)** | install [Ollama](https://ollama.com), then `ollama pull qwen2.5:7b` | private, no per-call cost; about 3-30 s per answer on a 16 GB M4 laptop |
| **Gemini** | `pip install -e ".[gemini]"`, set `GOOGLE_API_KEY` in `.env` | questions and footage descriptions leave the site |
| **Claude** | `pip install -e ".[anthropic]"`, set `ANTHROPIC_API_KEY` in `.env` | questions and footage descriptions leave the site |

`NIGHTWING_LLM=auto` (the default) uses the first available of Gemini key, Anthropic key, Ollama, offline. Force one with `--llm ollama|gemini|anthropic|offline`. Only the local model and the offline analyst have been scored; hosted models can be compared with `scripts/compare_llms.py`.

## Run it as a service

`nightwing serve` keeps one index for one site up to date: post telemetry and frame captions, get alerts back in the same response and on a webhook.

```bash
cp .env.example .env                           # set NIGHTWING_API_KEY, e.g. from: openssl rand -hex 32
docker compose up -d                           # API on :8000, dashboard on :8501, both on loopback only
docker compose exec api nightwing replay       # push the simulated day through it
```

```bash
curl -s localhost:8000/v1/ingest -H "Authorization: Bearer $NIGHTWING_API_KEY" -H "Content-Type: application/json" -d '{
  "telemetry": [{"ts": "2026-11-30T16:02:00Z", "lat": 18.52043, "lon": 73.85674, "alt_m": 35, "battery_pct": 81}],
  "frames": [{"ts": "2026-11-30T16:02:01Z", "description": "Grey smoke rising at the warehouse."},
             {"ts": "2026-11-30T16:02:05Z", "description": "Thick grey smoke at the warehouse."}]}'
```

| Endpoint | |
|---|---|
| `POST /v1/ingest` | telemetry and frame captions in, new alerts out; resending a `frame_id` is safe |
| `GET /v1/alerts` · `/v1/entities` · `/v1/frames/{id}` · `/v1/search?q=` | read the index |
| `POST /v1/ask` · `GET /v1/summary` | the analyst, over the last 24 hours |
| `GET /healthz` · `/readyz` · `/metrics` | probes and Prometheus metrics |

It resumes after a crash or restart, applies a retention limit, retries webhooks and logs JSON. Interactive API docs are at `/docs`. **Read [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) before exposing it**: one instance per index, and the dashboard has no login of its own.

## Results at a glance

Measured on the simulated day, where the ground truth of every frame is known. Reproduce with `make eval` and `make bench`.

| | Result |
|---|---|
| Alerts on the 24 h scenario | **15 / 15 expected alerts**, none missed in 10 noise seeds; precision 0.994 |
| Detection from captions | F1 **0.956** (precision 0.976, recall 0.937) |
| Zone placement | **100%**, and **99.9%** with location words removed from every caption |
| Entity resolution | purity **1.000**; 1.007 entities per real actor |
| Real-time cost | p95 **0.13 ms** per frame |
| Robustness | alert recall still **100%** at 4× caption noise (precision 0.85) |
| Scale | 200k frames (222 h) at 6,600 frames/s into 147 MB; queries 15-65 ms; agent brief flat at ~1,150 tokens |
| Analyst Q&A | local qwen2.5:7b covered **95-98%** of the expected facts on a 10-question set in two runs, with every cited time and frame number traceable |
| Real video | keyframe selection cut VLM calls by **97-98%** on two CC-licensed drone clips |

**These are simulation results.** Accuracy on real patrol footage has not been measured, because that needs labelled footage; see [limitations](#limitations-and-next-steps).

## What it does

- **A physically consistent simulator.** A flight model flies scheduled patrols over a mapped property. Each frame describes exactly what falls inside the projected camera footprint, with VLM-style noise: missed objects, dropped attributes, colourless IR frames at night, and occasional hallucinations. Ground truth is kept for every frame.
- **Telemetry fusion.** The camera's optical axis is projected onto the site map, so every detection is placed in a zone, even when the caption doesn't say where it is.
- **Entity resolution without continuous tracking.** A patrol drone sees each zone for about a minute every half hour. The tracker re-identifies "the same blue F150" by colour, make, model, plate, clothing, place and recency, counts visits, and measures dwell time. Attribute-less night-time fragments are merged back in.
- **Deterministic, auditable alerting.** 15 declarative rules covering security and flight safety, with cooldowns, escalation, two-frame confirmation and a recommended action on every alert. No LLM sits on the alert path.
- **Frame-by-frame index.** SQLite with FTS5, structured indexes, entity and visit tables, and CLIP vectors. It answers plain-English queries ("people at the main gate after 10pm"), full-text queries and text-to-image semantic search.
- **A LangChain analyst with real context management.** A bounded situation brief that stays at about 1,150 tokens whether the footage is 11 hours or 9 days long, retrieval tools instead of prompt stuffing, middleware that prunes and summarises long chats, follow-up memory per thread, and a grounding check that flags any cited time or frame number not found in the evidence.
- **Interactive 3D dashboard.** The property as a WebGL model: the drone's flight path at true altitude, the camera's line of sight to the ground, detections and alert beacons, a replay with a scrubbable playhead, and every flight of the day coloured by battery, wind, GNSS or link margin.
- **Deployable.** An authenticated HTTP service with crash recovery, retention, webhooks and metrics, a container image, and CI that replays a full day through it.
- **Runs offline by default.** A local qwen2.5:7b (Ollama) for the agent and qwen2.5-VL / BLIP + CLIP for vision. Gemini or Claude is one environment variable away, and with no LLM at all a deterministic analyst still answers.
- **Measured, not asserted.** A ground-truth evaluator, an automated test suite, a noise-robustness sweep, a geo-projection ablation, a scalability benchmark up to 200k frames, and side-by-side LLM/VLM comparisons.

## Commands

| Command | |
|---|---|
| `nightwing run [--realtime --speed 120]` | the live log: sightings, arrivals, departures and alerts as the day is replayed (optionally paced against the clock) |
| `nightwing alerts --severity high` | alerts from the index |
| `nightwing query "people at the main gate after 10pm"` | natural-language search, collapsed into sightings |
| `nightwing semantic "smoke near a building"` | CLIP semantic search |
| `nightwing brief --budget 600` | the exact bounded context the LLM receives |
| `nightwing ask "What objects were in the video?"` | one-shot question |
| `nightwing chat` | multi-turn session with follow-up memory |
| `nightwing summary` | one-sentence summary + key events |
| `nightwing evaluate --seeds 10 [--noise 2] [--zone-omit 1.0]` | ground-truth metrics, stress tests and ablations |
| `nightwing bench --frames 10000,50000,200000` | scalability benchmark |
| `nightwing ingest-video FILE --vlm blip/ollama/gemini` | real footage through a VLM into the index |
| `nightwing summarize-video results/video/<run>/report.json` | one-sentence narrative of a real clip from its keyframe captions |
| `nightwing serve` · `nightwing replay` · `nightwing check-config` | the live service, a client that streams the simulated day into it, and a config check for deployments |
| `nightwing dashboard` | Overview (3D activity), 3D replay, Search, Analyst chat, Real video, Flight safety (3D); open a tab directly with `?tab=replay`, `?tab=safety`, ... |

## Architecture

```mermaid
flowchart LR
    TEL["Telemetry 1 Hz"] --> BUF["Reorder buffer<br/>(5 s watermark)"]
    VID["Frames<br/>(sim captions, VLM<br/>or HTTP ingest)"] --> BUF
    BUF --> PER["Perceiver<br/>caption parser /<br/>VLM objects"]
    BUF --> SAFE["Safety rules"]
    PER --> GEO["Geo-projection<br/>camera ray -> zone"]
    GEO --> TRK["Tracker<br/>entities, visits, dwell"]
    TRK --> SEC["Security rules"]
    SEC & SAFE --> OUT["Alerts: console,<br/>JSONL, webhook"]
    PER & TRK & SEC & SAFE --> DB[("SQLite index<br/>frames + FTS5, detections,<br/>entities, alerts, telemetry,<br/>digests, CLIP vectors")]
    TRK --> MEM["Situation memory<br/>15-min digests"] --> DB
    DB <--> AG["LangChain analyst<br/>8 tools + bounded brief"]
    AG <--> LLM["LLM: qwen2.5 (local) /<br/>Gemini / Claude / offline"]
    AG <--> UI["CLI / dashboard / API"]
```

The system runs at two speeds, kept apart on purpose:

- **Hot path (every frame, milliseconds):** parse, geo-zone, track, evaluate rules, write the index, emit alerts. Deterministic, no LLM.
- **Analyst path (on demand, seconds):** the LangChain agent uses retrieval tools over the index to answer, summarise and recommend.

Full diagrams (sequence, data model, tracker decision flow, context layers, video path) are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Design decisions

1. **Text is the contract between perception and reasoning.** Every frame becomes a caption, plus structured objects when a VLM returns JSON. The simulator is then a faithful stand-in for a VLM, any VLM can be swapped in without touching the tracker or rules, and the same text powers full-text search and the agent's evidence.
2. **Rules raise alerts; the LLM explains them.** Alerts need millisecond latency, exact reproducibility, an audit trail and must keep working when a model is slow or offline. The LLM adds value in explanation, summarisation and recommendations, where judgement and language matter.
3. **Re-identify by attributes, not by frame-to-frame tracking.** A patrol drone revisits each zone every 30 minutes, so there is no continuous track to follow. Attribute compatibility plus place and recency is how a person would say "same truck as this morning". An inverted attribute index keeps matching cost flat as entities accumulate.
4. **Confirm before announcing.** Nothing is logged or alerted from a single frame, and detections below 0.6 confidence are indexed but never tracked. This is the main defence against VLM hallucinations, and it costs one frame interval.
5. **SQLite + FTS5 at the edge.** Zero operations on the dock computer, one file to back up, concurrent reads during writes (WAL), full-text search built in. Benchmarked to 200k frames; where it would be replaced is described in [ARCHITECTURE.md §9](docs/ARCHITECTURE.md#9-beyond-one-site).
6. **Local models by default.** On-prem inference keeps property footage on the property, costs nothing per call and makes the project reproducible without keys. Hosted models are a configuration switch.
7. **Fuse telemetry into perception.** Geo-projection makes zone assignment independent of what the VLM chooses to mention. Removing all location words from captions leaves zone accuracy at 99.9%.

## The analyst and context management

The analyst ([`agent/analyst.py`](src/nightwing/agent/analyst.py)) is a LangChain `create_agent` tool-calling agent with a LangGraph checkpointer. It has eight tools ([`agent/tools.py`](src/nightwing/agent/tools.py)): `search_footage`, `find_sightings`, `list_alerts`, `entity_profile`, `list_entities`, `frame_details`, `timeline`, `recommend_actions`.

Context is managed in layers, so the agent behaves the same on an hour of footage or a week, and answers stay checkable:

1. **Hierarchical memory.** While the pipeline runs, every 15-minute window is digested (who was seen, arrivals, alerts, salience) and stored ([`agent/memory.py`](src/nightwing/agent/memory.py)).
2. **Bounded situation brief.** Rebuilt for every model call from digests, alerts and confirmed entities, filled greedily by priority up to a token budget (default 1,200). Measured: 1,165 tokens at 11 h of footage, 1,130 at 222 h.
3. **Retrieval, not stuffing.** Specifics come from tools that return short, citation-rich text (times, frame numbers).
4. **Conversation hygiene.** `ContextEditingMiddleware` clears old tool outputs past 5k tokens; `SummarizationMiddleware` compacts older turns past 7k; `ModelCallLimitMiddleware` stops runaway loops.
5. **Deterministic routing where the small model is unreliable.** For advice and drone-health questions the right tool runs up front and its output is attached to the question; the model still chooses how to answer. This took the local model from 0.83-0.88 to 0.95-0.98 on the question set.
6. **Grounding check.** Every time of day and frame number in an answer must appear in the evidence the model was given; otherwise it is flagged as unverified. The one-sentence summary is written deterministically, and an LLM rewrite is accepted only if every number and time survives it.

If no LLM is configured, or the model call fails, `OfflineAnalyst` answers the same question types (summaries, objects, alerts, entity history with follow-ups, recommendations, search) using the same tools.

## Real footage and VLMs

[`perception/video.py`](src/nightwing/perception/video.py) samples a video at 1 fps and keeps only keyframes whose perceptual hash (dHash) changed by 20+ bits, plus a heartbeat every 8 s. [`perception/vlm.py`](src/nightwing/perception/vlm.py) provides three interchangeable backends:

```bash
ollama pull qwen2.5vl:3b                                  # or use --vlm blip / --vlm gemini
bash scripts/fetch_sample_videos.sh                       # two CC-licensed drone clips (24 MB)
nightwing ingest-video data/videos/oak_park_residential.webm --vlm ollama --zone driveway
nightwing semantic "a red train caboose next to a house" --db data/video.db
```

| Backend | Model | Output | Speed (M4, 16 GB) |
|---|---|---|---|
| `blip` | BLIP-base captioner + CLIP ViT-B/32 zero-shot tags | short generic caption + tags | ~0.3 s / frame |
| `ollama` | qwen2.5-VL 3B (local) | security-style caption + JSON object list | ~10-20 s / frame (17.6 s median measured) |
| `gemini` | Gemini Flash (API) | security-style caption + JSON object list | network-bound |

Captions and objects go through the same pipeline as simulated frames, and `nightwing summarize-video` condenses a clip's keyframe captions into one sentence. Without a DJI `.SRT` telemetry sidecar, the clip is treated as a hover over a chosen zone. CLIP image embeddings of every keyframe enable text-to-image search.

**What the real footage showed.** qwen2.5-VL correctly names the red caboose at Glencoe station that BLIP calls "a small town", and gives colours and vehicle states. It also fails in characteristic ways: with the first prompt it sometimes echoed the JSON schema back, said "no vehicles visible" while listing a car, or emitted zero-count placeholder objects. A small **output guard** in the perceiver rejects those (8.7% of object entries across the 93-keyframe ingest). A revised prompt, re-run on the full footage, removed the schema echoes and contradictions (9 to 0) but produced 31 zero-count placeholder entries instead, which the guard also rejects. Details are in the [report](report/Nightwing_Report.pdf), section 7.5.

Why both BLIP and CLIP: BLIP writes sentences, but they are generic ("an aerial view of a neighborhood with houses and trees"). CLIP can't write, but scores how well the image matches a list of security-relevant phrases, so the two together give a cheap, fully local baseline. Its embeddings also power semantic search. The generative VLM is far more useful for security logging because it names colours, actions and locations; it is also roughly 30× slower, which is why keyframe selection matters. Measured examples are in [`results/vlm_comparison.md`](results/vlm_comparison.md).

> **Commercial use:** the default local VLM, Qwen2.5-VL **3B**, is released under a research-only licence. Set `NIGHTWING_VLM_MODEL=qwen2.5vl:7b` (Apache-2.0, needs more memory) for commercial deployments. The 7B model has not been measured here.

## Dashboard

`nightwing dashboard` opens a Streamlit app (dark theme) at http://localhost:8501. The 3D views are deck.gl scenes rendered in the browser, so they need no extra install and work offline: drag to pan, right-drag to rotate and tilt, scroll to zoom, hover for details.

| | |
|---|---|
| ![Overview](docs/images/dashboard_overview.jpg) | ![3D replay](docs/images/dashboard_replay.jpg) |
| **Overview.** KPIs, the one-sentence summary, a severity-ranked alert feed with recommendations, and a 3D view of where activity happened (column height = distinct people and vehicles, colour = worst alert). | **3D replay.** Pick a time window and scrub the playhead: the drone's path at true altitude, cyan camera sight-lines (the geo-projection), detections in their zones and alert beacons. Here, the loitering incident at midnight. |
| ![Flight safety](docs/images/dashboard_safety.jpg) | ![Real video](docs/images/dashboard_video.jpg) |
| **Flight safety.** Every flight of the day in 3D, coloured by how close a metric came to its limit; risky segments are drawn on top. The altitude excursion and the geofence jump stand out as outliers. | **Real video.** Plays the CC-licensed clip with the VLM's captions as subtitle tracks (one for captions, one for parsed detections), a jump-to-keyframe control, and every keyframe the VLM saw. |

The Analyst tab is a chat with the agent (follow-ups keep context; each answer shows the tools it used and whether its citations were verified), and Search runs the plain-English, full-text and CLIP queries.

## Testing and evaluation

```bash
pip install -e ".[all]"
pytest -m "not models"                         # everything that needs no model weights, under a minute
pytest                                         # adds live-model checks; they skip if no model is installed
nightwing evaluate --seeds 10                  # ground-truth metrics
nightwing evaluate --seeds 5 --noise 3         # stress test
python scripts/check_quality.py                # the accuracy floors CI enforces
```

The suite covers each stage and the whole pipeline, messy inputs (shuffled delivery, duplicates, missing telemetry, garbage captions, malformed VLM output), emergencies, crash recovery, the HTTP service, webhooks, the agent (driven by a scripted model) and the dashboard (run headless). [docs/TESTING.md](docs/TESTING.md) has the full tables and the bugs the evaluator caught.

| Caption noise (5 seeds) | Detection F1 | Alert recall | Alert precision |
|---|---|---|---|
| ×1 (default) | 0.959 | 1.00 | 0.99 |
| ×2 | 0.913 | 1.00 | 0.96 |
| ×4 | 0.821 | 1.00 | 0.85 |

`nightwing bench` streams synthetic patrols with 800 different vehicles and people into a fresh index:

| Footage | Frames | Ingest | Index size | NL query | Full-text | Entity profile | Agent brief |
|---|---|---|---|---|---|---|---|
| 11 h | 10,000 | 10,589 fps | 11 MB | 2.4 ms | 0.7 ms | 0.03 ms | 1,165 tokens |
| 56 h | 50,000 | 8,730 fps | 40 MB | 17 ms | 3.8 ms | 0.15 ms | 1,154 tokens |
| 222 h | 200,000 | 6,616 fps | 147 MB | 58 ms | 15 ms | 1.0 ms | 1,130 tokens |

Query time grows with the number of matching rows, not with the size of the index. The context the LLM sees does not grow at all.

## Configuration

| File | Purpose |
|---|---|
| [`config/property.yaml`](config/property.yaml) | site map (zones as polygons in metres from the dock), geofence, flight limits, quiet hours, allowlist and watchlist |
| [`config/rules.yaml`](config/rules.yaml) | alert rules: type, thresholds, severity, escalation, cooldown, message and recommendation templates |
| [`scenarios/lakeview_24h.yaml`](scenarios/lakeview_24h.yaml) | the simulated day: patrol schedule, routes, scripted actors, telemetry faults, caption noise and the expected alerts used for evaluation |
| `.env` | models, API keys and service settings; every variable is explained in [`.env.example`](.env.example) |

To use your own site, copy `config/` somewhere, edit it, point `NIGHTWING_CONFIG_DIR` at it and run `nightwing check-config`. Mistakes such as an unknown zone or a misspelled rule type stop the service at startup instead of silently disabling a rule.

Adding a rule is usually YAML only. For example, flagging any vehicle parked at the main gate for 10 minutes:

```yaml
  - id: gate_blocked
    type: dwell
    title: Gate blocked
    object_class: vehicle
    zones: [main_gate]
    min_dwell_s: 600
    severity: medium
    cooldown_s: 3600
    message: "{label} has been stopped at the {zone} for {dwell_min} min, {time}."
    recommendation: "Check whether the gate is obstructed; call the driver via the intercom."
```

## Limitations and next steps

- **Not validated on real patrols.** All accuracy figures come from simulated captions. Real VLMs fail in less predictable ways. Before relying on it, label a few hundred of your own frames and measure. Treat it as an aid to a person, not a replacement for a certified alarm system.
- **One drone, one site, one process per index.** Telemetry is keyed by timestamp and tracking state is in memory. Run one service per drone.
- **Re-acquisition duplicates.** When an intruder is re-seen without distinguishing attributes, a second after-hours alert can fire before the consolidation pass merges the fragment (this is most of the precision loss at high noise). Next step: run consolidation before presence rules, and use appearance embeddings for re-identification.
- **No bounding boxes.** Counting, plate OCR and precise localisation within a zone need a detector (YOLO-class) in front of the VLM, with the VLM only describing detector-triggered crops.
- **Closed loop.** Recommendations are text. The natural next step is letting the agent re-task the drone (hold over a zone, light, speaker) behind a human-approval gate.
- **Richer video summarisation.** Clip summaries condense the keyframe captions (text). A VLM pass over the keyframe sequence itself would capture motion and narrative ("a white car arrives, parks, two people walk to the house").
- **Multi-day memory.** Visit counting is windowed per 24 h. Weekly patterns ("this van comes every Tuesday") would need a second digest tier.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `nightwing: command not found` | Activate the environment first: `source .venv/bin/activate`. |
| Answers say `offline` instead of a model name | No LLM was reachable, so the deterministic analyst answered. Start Ollama (open the app, or `ollama serve`) and `ollama pull qwen2.5:7b`, or set a key in `.env`. |
| The first question takes 20-40 s | The local model is loading into memory. Later answers take a few seconds; `nightwing ask "hi"` warms it up. The dashboard warms it in the background on start. |
| Gemini returns `503 UNAVAILABLE` | Google's model is temporarily overloaded. Retry, or switch to the lighter model for that run: `NIGHTWING_LLM=gemini NIGHTWING_MODEL=gemini-3.5-flash-lite nightwing chat`. |
| `Port 8501 is not available` | A dashboard is already running. Open http://localhost:8501, or start another with `nightwing dashboard --port 8502`. |
| `Refusing to listen on ... without authentication` | Set `NIGHTWING_API_KEY`. Without a key the service only listens on localhost. |
| The Search or Analyst view of a live index misses older footage | They cover the last 24 hours. `GET /v1/search` and `/v1/alerts` cover everything retained. |
| The Real video tab says the clip is not on this machine | Run `bash scripts/fetch_sample_videos.sh` (24 MB from Wikimedia Commons). |
| The first BLIP/CLIP run or semantic search is slow | The model weights download once from Hugging Face, then load from the local cache. |

## Built with AI assistance

I built this with Claude Code as a pair programmer: I set the design and the acceptance criteria, it drafted most of the code, and I reviewed, ran and corrected the results. The first drafts had real bugs, such as a tracker that split one car into several at night, and a grounding check that counted the model's own answer as evidence. Tests and the ground-truth evaluator found them; they are listed in [docs/TESTING.md](docs/TESTING.md). Building the evaluator first mattered most, because it turned "looks right" into numbers the generated code had to meet.

## Licence, data and models

The code is released under the [MIT licence](LICENSE). Models and footage keep their own licences.

Sample drone footage, downloaded by `scripts/fetch_sample_videos.sh` from Wikimedia Commons. The clips are not committed; the keyframes in `results/` and the video screenshots are derived from them and keep the same licences:

- "Glencoe ON train station 360 drone 4k 2017-10-18" by SoftwareSimian, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) ([source](https://commons.wikimedia.org/wiki/File:Glencoe_ON_train_station_360_drone_4k_2017-10-18.webm))
- "Drone video of residential neighborhood near Frank Lloyd Wright's home and studio in Oak Park, IL" by JeffSq, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) ([source](https://commons.wikimedia.org/wiki/File:Drone_video_of_residential_neighborhood_near_Frank_Lloyd_Wright%27s_home_and_studio_in_Oak_Park_,_IL.webm))

Models, downloaded only if you use them: BLIP (Salesforce, BSD-3-Clause), CLIP (OpenAI, MIT), Qwen2.5 7B (Alibaba, Apache-2.0) and Qwen2.5-VL 3B (Alibaba, **research use only**; the 7B version is Apache-2.0).

The property, people, vehicles and plates in the simulation are fictional.
