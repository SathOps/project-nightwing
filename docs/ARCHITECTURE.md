# Architecture

This document describes how Nightwing is put together and why. The README has the short version; this is the long one.

**How the architecture was arrived at.** The main options were compared before writing the pipeline: an LLM in the alert path versus deterministic rules with the LLM on top (the two-speed split), raw pixels versus text as the interface between perception and reasoning, and SQLite at the edge versus a server database. The requirements and acceptance criteria in [FEATURE_SPEC.md](FEATURE_SPEC.md) were fixed first, and each choice was then validated by measurement rather than taken on trust: alert latency and accuracy against the simulator's ground truth, zone accuracy with and without geo-projection, and index size and query latency up to 200k frames (section 8 and [TESTING.md](TESTING.md)).

- [1. System overview](#1-system-overview)
- [2. Life of a frame](#2-life-of-a-frame)
- [3. Data model and index](#3-data-model-and-index)
- [4. Entity resolution](#4-entity-resolution)
- [5. Alerting](#5-alerting)
- [6. The analyst agent and context management](#6-the-analyst-agent-and-context-management)
- [7. Real footage and VLMs](#7-real-footage-and-vlms)
- [8. Design decisions](#8-design-decisions)
- [9. Beyond one site](#9-beyond-one-site)

## 1. System overview

```mermaid
flowchart LR
    subgraph Dock["Drone dock (edge computer)"]
        direction LR
        subgraph Sources
            TEL["Telemetry<br/>1 Hz pose, battery,<br/>GNSS, wind, link"]
            VID["Video<br/>simulated captions or<br/>real frames"]
        end
        subgraph Perception
            KF["Keyframe selector<br/>dHash change detection"]
            VLM["VLM<br/>BLIP+CLIP / qwen2.5-VL / Gemini"]
            PARSE["Caption parser<br/>text -> detections"]
            GEO["Geo-projection<br/>camera ray -> zone"]
        end
        subgraph Reasoning["Real-time reasoning (deterministic)"]
            TRK["Tracker<br/>entity resolution,<br/>visits, dwell"]
            RULES["Rule engine<br/>15 declarative rules"]
        end
        subgraph Storage
            DB[("SQLite (WAL)<br/>frames + FTS5<br/>detections, entities<br/>events, alerts<br/>telemetry, digests<br/>CLIP vectors")]
            MEM["Situation memory<br/>15-min digests"]
        end
        AGENT["LangChain analyst<br/>8 tools, bounded brief,<br/>follow-up threads"]
        LLM["LLM<br/>Ollama qwen2.5:7b (default)<br/>Gemini / Claude (optional)"]
    end
    OUT["Operator<br/>CLI, dashboard,<br/>webhook, JSONL"]

    VID --> KF --> VLM --> PARSE
    VID -- "sim captions" --> PARSE
    TEL --> GEO
    PARSE --> GEO --> TRK --> RULES
    TEL --> RULES
    PARSE --> DB
    TRK --> DB
    RULES --> DB
    RULES --> OUT
    TRK --> MEM --> DB
    DB <--> AGENT <--> LLM
    AGENT <--> OUT
```

There are two speeds in the system, kept strictly apart:

| Path | Latency budget | What runs | LLM involved? |
|---|---|---|---|
| **Hot path** (every frame / telemetry sample) | milliseconds | parse, geo-zone, track, rules, index, alert | No |
| **Analyst path** (on demand) | seconds | retrieval tools, summarisation, recommendations, Q&A | Yes |

An alert never waits for a language model. If the LLM is slow, rate-limited or offline, alerts still fire on time and the analyst falls back to a deterministic answerer that uses the same tools.

## 2. Life of a frame

```mermaid
sequenceDiagram
    autonumber
    participant S as Streams
    participant B as Reorder buffer
    participant P as Perceiver
    participant G as Geo-projection
    participant T as Tracker
    participant R as Rules
    participant I as Index
    participant M as Memory
    S->>B: telemetry / frame (possibly late or duplicated)
    B->>B: hold until watermark (5 s) passes, emit in time order
    B->>R: telemetry -> safety rules (sustained-threshold checks)
    B->>P: frame + caption (or VLM JSON)
    P->>P: anchor nouns, attach colour/make/model/plate/clothing/action/place
    P->>G: detections without a place
    G->>G: latest fresh telemetry -> camera ray -> ground point -> zone
    G->>T: detections (confidence >= 0.6 only)
    T->>T: match to entity (attribute index + recency), update visits and dwell
    T->>R: entities touched by this frame
    R->>R: action / dwell / presence / visit-count / watchlist rules, cooldowns, escalation
    R-->>S: alerts (console, JSONL, webhook)
    P->>I: frame row, FTS row, detection rows (batched)
    T->>M: events -> 15-minute digest
```

Measured on the 24-hour scenario: median frame latency **0.02 ms**, p95 **0.13 ms**, about **8,400 frames/s** sustained. The frame interval is 4 seconds, so the hot path uses well under 0.01% of its budget.

## 3. Data model and index

```mermaid
erDiagram
    FRAMES ||--o{ DETECTIONS : contains
    FRAMES ||--o| EMBEDDINGS : "CLIP vector"
    FRAMES ||--|| FRAMES_FTS : "full-text"
    ENTITIES ||--o{ DETECTIONS : "resolved to"
    ENTITIES ||--o{ EVENTS : logs
    ENTITIES ||--o{ ALERTS : raises
    TELEMETRY ||--o{ FRAMES : "pose at"
    SUMMARIES }o--o{ EVENTS : digests

    FRAMES {
        int frame_id PK
        text ts "ISO-8601, indexed"
        text mission_id
        text description
        text camera_zone "from geo-projection"
        real lat_lon_alt
        text image_path
    }
    DETECTIONS {
        int id PK
        int frame_id FK
        text object_class "indexed with ts"
        text subtype_color_make_model_plate
        text action
        text zone "indexed with ts"
        text entity_id "indexed with ts"
        real confidence
    }
    ENTITIES {
        text entity_id PK
        text label
        json visits "start, end, route"
        text allowlisted
        text watchlisted
    }
    ALERTS {
        text alert_id PK
        text ts
        text rule_id
        text severity
        text message
        text recommendation
    }
```

Queries come in at three levels of structure:

| Query | Mechanism | Example |
|---|---|---|
| Structured | composite B-tree indexes on `(object_class, ts)`, `(zone, ts)`, `(entity_id, ts)` | all person detections in the main gate zone after 22:00 |
| Natural language | rule-based parser to `QueryFilter`, results collapsed into *sightings* | "show all truck events", "people at the main gate after 10pm" |
| Full text | FTS5 with Porter stemming, BM25 ranking, snippets | "ladder", "plate MH14" |
| Semantic | CLIP ViT-B/32 vectors, cosine similarity | "a red train caboose next to a house" (text-to-image on real footage) |

A *sighting* is consecutive detections of one entity with no gap longer than 10 minutes. "Show all truck events" therefore returns six rows (arrive, parked, leave, x2) rather than forty near-identical frames.

## 4. Entity resolution

A patrol drone sees each zone for about 30-60 seconds every 30 minutes, so frame-to-frame IoU tracking does not apply. The tracker matches detections to entities the way a human analyst would: by what the thing looks like, where it is and how recently it was seen.

```mermaid
flowchart TD
    D[Detection] --> C{Candidates:<br/>entities sharing colour/make/<br/>model/plate/clothing<br/>+ recently seen entities}
    C --> K{Compatible?<br/>no attribute conflicts,<br/>subtype family matches}
    K -- no --> N[New entity]
    K -- yes --> S{Shared<br/>attributes?}
    S -- "yes (score>0)" --> M[Best score, then most recent]
    S -- no --> W{Same zone and<br/>seen < 15 min ago,<br/>or stationary there<br/>and never seen leaving?}
    W -- yes --> M
    W -- no --> N
    M --> V{New visit?<br/>after an exit, or long absence<br/>that is not a stationary gap<br/>and not a departure}
    V --> U[Update dwell, route,<br/>actions, attributes]
    N --> F[Unannounced until<br/>a second frame confirms it]
    F -.-> X[Periodic consolidation:<br/>attribute-less fragment co-located<br/>with exactly one strong entity is merged]
```

Ground-truth evaluation over 10 noise seeds: **purity 1.000** (no entity ever mixes two real actors), **1.007 entities per actor** on average.

## 5. Alerting

Rules are declared in `config/rules.yaml`. Each has a `type` that maps to a small evaluator:

| Type | Rules | Fires when |
|---|---|---|
| `action` | perimeter_breach, tampering | a person is seen doing a listed action (in listed zones) |
| `dwell` | loitering, unattended_object | continuous presence in a zone exceeds a threshold; can escalate |
| `presence` | after_hours_person, unknown_vehicle_after_hours, hazard | something is present under a condition (quiet hours), after N confirming frames |
| `visit_count` | repeat_vehicle | an entity's visits in a window reach N |
| `watchlist` | watchlist_match | a watch-listed entity is seen |
| `telemetry` | low_battery, altitude_ceiling, high_wind, gps_degraded, link_degraded | a telemetry field crosses a limit for a sustained time |
| `geofence` | geofence_breach | the drone's position leaves the geofence polygon |

All firing goes through one function that handles cooldowns (per rule and entity), de-duplication and escalation (a higher severity always fires, even inside a cooldown). Messages and recommendations are templates, so operators can edit wording without touching code.

## 6. The analyst agent and context management

The agent is a LangChain `create_agent` tool-calling agent with LangGraph checkpointing. Its context is managed in four layers:

```mermaid
flowchart LR
    subgraph Prompt["What the model sees on each call"]
        SYS["System prompt<br/>(role, grounding rules)"]
        BRIEF["Situation brief<br/><= 1,200 tokens<br/>rebuilt every call"]
        HIST["Conversation<br/>(thread checkpoint)"]
    end
    IDX[("Index")] -- "alerts, entities,<br/>salient digests" --> BRIEF
    IDX <-- "8 tools: search, sightings,<br/>alerts, entity profile, entities,<br/>frame, timeline, recommend" --> TOOLS["Tool calls"]
    TOOLS --> HIST
    HIST -- "> 5k tokens:<br/>clear old tool outputs" --> CE["ContextEditing"]
    HIST -- "> 7k tokens:<br/>summarise old turns" --> SUM["Summarization"]
    ANS["Answer"] --> GC{"Grounding check:<br/>every time and frame<br/>cited is in evidence?"}
```

1. **Bounded situation brief.** Built from the stored 15-minute digests. Lines carry priorities (header > alerts > entities > recent windows > salient old windows > routine-window count) and the lowest-priority lines are dropped until the budget is met. Measured size: 1,165 tokens at 11 hours of footage, 1,130 tokens at 222 hours.
2. **Retrieval instead of stuffing.** Specifics come from tools, which return short, citation-rich text (times, frame numbers), not raw rows.
3. **Tool-output pruning** (`ContextEditingMiddleware`) once the thread passes 5k tokens.
4. **Summarisation** (`SummarizationMiddleware`) of older turns past 7k tokens, keeping the last 10 messages verbatim.

For two intents where the local 7B model proved unreliable at picking the tool (advice, drone health), the tool is run deterministically and its output attached to the question before the model is called.

On top of that, every answer goes through a **grounding check**: any time of day or frame number the model cites must exist in the tool outputs, user turns or brief it was given. Unverifiable times are flagged in the UI. The one-sentence summary has a similar fact-preservation check: if an LLM rewrite drops or changes any number or time from the deterministic draft, the draft is used instead.

## 7. Real footage and VLMs

```mermaid
flowchart LR
    V[Video file] --> S["Sample every 1 s"] --> H{"dHash Hamming<br/>distance >= 20<br/>or 8 s since last?"}
    H -- no --> X[skip]
    H -- yes --> K[Keyframe] --> VLM{VLM backend}
    VLM -- blip --> B["BLIP caption +<br/>CLIP zero-shot tags"]
    VLM -- ollama --> Q["qwen2.5-VL 3B<br/>caption + JSON objects"]
    VLM -- gemini --> G["Gemini Flash<br/>caption + JSON objects"]
    B & Q & G --> F["Frame(description, vlm_objects)"]
    SRT["DJI .SRT telemetry<br/>(if present)"] --> P
    F --> P["Same pipeline as simulated data"]
    K --> E["CLIP image embedding"] --> DB[("embeddings")]
```

Keyframe selection cut VLM calls by **97.1-97.9%** on the two sample clips (32 of 1,539 and 124 of 4,234 frames at default settings).

## 8. Design decisions

Each decision lists the alternative considered and why it lost.

**D1. Text is the contract between perception and reasoning.** Every frame becomes a caption (from the simulator or a VLM), optionally with structured objects. *Alternative:* feed raw detector boxes downstream. *Why text:* it makes the simulator a faithful stand-in for a VLM, lets any VLM be swapped in without touching the tracker or rules, and the same captions power full-text search and the agent's evidence.

**D2. Deterministic rules for alerts, LLM for analysis.** *Alternative:* let the LLM decide what is alarming. *Why not:* alerts need millisecond latency, exact reproducibility, auditability ("why did this fire?") and must work when the model is down. The LLM adds value where judgement and language matter: explaining, summarising, recommending.

**D3. Attribute-based entity resolution instead of visual tracking.** A patrol drone revisits each zone every half hour; there is no continuous track to follow. Matching on colour, make, model, plate, clothing, place and recency is what "the same blue F150 as this morning" actually means.

**D4. Confirm before announcing.** A single frame never creates a logged entity or a presence alert (two-frame confirmation; low-confidence detections are indexed but not tracked). This is the main defence against VLM hallucinations, and it costs one frame interval (4 s) of latency.

**D5. SQLite + FTS5 at the edge.** *Alternatives:* Postgres, Elasticsearch, a vector database. *Why SQLite:* zero operations on a dock computer, single file to back up, WAL mode for concurrent read/write, FTS5 built in. Measured: 147 MB and 6,600 frames/s ingest at 200k frames (about 9 days of patrols), with interactive query latency. Section 9 shows where it would be swapped out.

**D6. Local LLM by default.** The default analyst runs qwen2.5:7b on Ollama: property footage never leaves the site, there is no per-call cost, no rate limit, and anyone can reproduce the results without an API key. Gemini or Claude can be switched on with one environment variable when quality matters more than locality. `results/llm_comparison.md` compares the local model with the offline analyst; a hosted-model run needs only a key and `scripts/compare_llms.py --providers offline,ollama,gemini`.

**D7. Geo-projection from telemetry.** Projecting the camera's optical axis onto the site map gives every detection a zone even when the caption does not mention one, which is the normal case for real VLM output. With location words removed from all captions, zone accuracy stays at 99.9%.

**D8. Watermark reorder buffer.** Telemetry and video come from different subsystems and can arrive out of order. A 5-second watermark buffer restores time order before processing. Tests show identical alerts with shuffled delivery.

## 9. Beyond one site

`nightwing serve` wraps the same pipeline for live use: batches arrive over HTTP, are sorted, processed under one lock and committed before the response is sent, so readers see new data at once. On startup the tracker is rebuilt from the index. [DEPLOYMENT.md](DEPLOYMENT.md) covers running it.

It is built for one drone at one site. What would change beyond that:

| Concern | Today | At larger scale |
|---|---|---|
| Transport | HTTP batches; captions produced by the sender | MQTT / gRPC from the dock, RTSP video with a VLM worker |
| Detection | caption parsing / VLM per keyframe | on-board detector (YOLO-class) for boxes, VLM for description on detector triggers |
| Re-identification | attribute matching | attribute matching + appearance embeddings, plate OCR |
| Storage | one SQLite file per site | SQLite at the edge, replicated to Postgres + object storage for footage |
| Vector search | NumPy brute force | sqlite-vec / FAISS past a few million frames |
| Access | one API key, no users | users and roles, per-site tenancy, audit log of questions and tool calls |
| Actions | recommendations | closed loop: dispatch the drone to a zone, spotlight/speaker, guard paging, each behind human approval |
