# Deployment

Nightwing runs next to the drone dock or on a small server: one container for the HTTP service, one for the dashboard, and optionally Ollama for the analyst model. There is no other infrastructure; the index is a single SQLite file.

- [Start it](#start-it)
- [Send it data](#send-it-data)
- [Your own site](#your-own-site)
- [Settings](#settings)
- [Security checklist](#security-checklist)
- [Operations](#operations)
- [What to know before relying on it](#what-to-know-before-relying-on-it)

## Start it

### Docker

```bash
cp .env.example .env            # set NIGHTWING_API_KEY, e.g. from: openssl rand -hex 32; edit config/ for your site
docker compose up -d
docker compose exec api nightwing replay      # optional: push the simulated day through it
```

Remove the demo data afterwards with `docker compose down -v` (this deletes the index volume).

For a local analyst model:

```bash
docker compose --profile llm up -d
docker compose exec ollama ollama pull qwen2.5:7b
docker compose restart api dashboard
```

On macOS, Docker cannot use the GPU, so run Ollama on the host instead and set `NIGHTWING_DOCKER_OLLAMA=http://host.docker.internal:11434` in `.env`.

### Without Docker

```bash
pip install ".[api,ui]"
export NIGHTWING_HOME=/var/lib/nightwing NIGHTWING_API_KEY=...
nightwing serve                               # http://127.0.0.1:8000
nightwing dashboard --db $NIGHTWING_HOME/data/live.db
```

Under systemd, use `Restart=always` and `Environment=NIGHTWING_HOME=...`. The service stops cleanly on SIGTERM: it writes the last batch and delivers queued webhooks.

## Send it data

`POST /v1/ingest` takes a batch of telemetry samples and frame captions in any order and returns the alerts it raised. The full schema is at `/docs` on a running service.

```json
{
  "telemetry": [{"ts": "2026-11-30T16:02:00Z", "lat": 18.52043, "lon": 73.85674, "alt_m": 35,
                 "heading_deg": 90, "gimbal_pitch_deg": -45, "battery_pct": 81}],
  "frames": [{"frame_id": 1801, "ts": "2026-11-30T16:02:01Z", "description": "Grey smoke rising at the warehouse.",
              "objects": [{"type": "smoke", "color": "grey", "confidence": 0.9}]}]
}
```

- **Captions come from you.** The service does not decode video. Run a vision model next to the camera and post its caption (and, optionally, its object list). `nightwing/perception/video.py` and `vlm.py` have a keyframe selector and three VLM backends you can reuse.
- **Telemetry** at about 1 Hz places detections on the map and drives the flight-safety rules. A frame without telemetry within 5 seconds is still processed, but only gets a zone if its caption names one.
- **Send your own `frame_id`** to make retries safe. A frame that was already processed is counted as a duplicate and skipped.
- **Timestamps** with an offset (`Z`, `+05:30`) are converted to the site's timezone. Without one they are taken as site time.
- **Post in time order.** Items inside one batch are sorted, but a batch older than the previous one is counted in `nightwing_late_items_total`.
- **Limits:** 8 MB, 5,000 telemetry samples and 1,000 frames per request. Timestamps more than 24 hours ahead are refused.

### Webhook

Set `NIGHTWING_WEBHOOK_URL` to receive each alert at or above `NIGHTWING_WEBHOOK_MIN_SEVERITY` as a JSON `POST`. The body is the alert plus a one-line `text` field, which Slack-compatible endpoints show as is. A failed delivery is tried up to five times with exponential backoff, on a background thread that never delays alerting; `4xx` responses other than 408 and 429 are not retried. De-duplicate on `alert_id`. Undelivered alerts are not kept across a restart, but they are always in the index.

## Your own site

1. Edit `config/property.yaml`: zones as polygons in metres from the dock, the geofence, flight limits, timezone, quiet hours, allowlist and watchlist.
2. Edit `config/rules.yaml`: thresholds, severities, cooldowns and message templates.
3. Run `nightwing check-config`. It exits with an error for unknown zones, misspelled rule types or missing fields, so it can gate a deployment.
4. Restart the service. Configuration is read at startup.

## Settings

| Variable | Default | |
|---|---|---|
| `NIGHTWING_API_KEY` | none | bearer token for everything except the health probes; required to listen beyond localhost |
| `NIGHTWING_WEBHOOK_URL`, `NIGHTWING_WEBHOOK_MIN_SEVERITY` | none, `high` | alert delivery |
| `NIGHTWING_RETENTION_DAYS` | keep everything (compose: 30) | delete older footage, alerts and entities; minimum 1 |
| `NIGHTWING_LLM`, `NIGHTWING_MODEL` | `auto`, per provider | analyst model |
| `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY` | none | hosted models; footage descriptions then leave the site |
| `OLLAMA_HOST` | `http://localhost:11434` | local models (in compose, set `NIGHTWING_DOCKER_OLLAMA`) |
| `NIGHTWING_LOG_LEVEL`, `NIGHTWING_LOG_FORMAT` | `INFO` for `serve`, `text` | `json` writes one object per line |
| `NIGHTWING_HOME` | current directory | holds `data/` and `.env` |
| `NIGHTWING_CONFIG_DIR` | `$NIGHTWING_HOME/config`, else the demo site | your `property.yaml` and `rules.yaml` |

## Security checklist

- **Put TLS in front.** The service speaks plain HTTP. Terminate TLS in a reverse proxy (Caddy, nginx, Traefik) and keep the published ports on loopback, as `compose.yaml` does.
- **Protect the dashboard.** It has no login and shows everything in the index. Expose it only behind a proxy that authenticates users, or over a VPN.
- **Use a long random key** and rotate it by changing the variable and restarting. There is a single key with full access; it does not distinguish readers from senders.
- **Rate-limit at the proxy.** The service bounds body size and concurrent questions, not request rate.
- **Captions are untrusted input.** They reach the analyst model, so text visible in a video could try to steer its answers. The model has read-only tools and alerts never depend on it, but treat its advice as advice.
- **Privacy.** The index is a log of people's movements and vehicles. Set a retention period, restrict access and check what your local law requires for video surveillance.

## Operations

**Probes.** `/healthz` says the process is up, `/readyz` that the index is readable. Both are open.

**Metrics.** `/metrics` is in Prometheus format and needs the key. Worth alerting on:

| Metric | Why |
|---|---|
| `nightwing_seconds_since_ingest` | the dock or its link went silent |
| `nightwing_webhook_failed_total`, `nightwing_webhook_dropped_total` | alerts that did not reach anyone |
| `nightwing_frames_without_telemetry_total`, `nightwing_late_items_total` | clock or transport problems |
| `nightwing_unreadable_frames_total` | captions the parser failed on |

**Backup.** Take a consistent copy while the service runs; copying the file directly can miss recent writes:

```bash
docker compose exec api python -c "import sqlite3; sqlite3.connect('/data/data/live.db').execute(\"VACUUM INTO '/data/backup.db'\")"
docker compose cp api:/data/backup.db .
```

**Upgrade.** Back up, pull, `docker compose up -d --build`. The index carries a schema version, and a newer index is refused by an older release rather than damaged.

**Disk.** About 5 MB per day of patrols (4.6 MB for the simulated day: 48 flights, 4,439 frames, 20,239 telemetry samples). Retention frees space for reuse; the file itself does not shrink.

## What to know before relying on it

- **One service per index, one drone per service.** A lock file stops a second service from opening the same index. Telemetry is keyed by timestamp, so two drones would overwrite each other. For several drones or sites, run one stack each.
- **After a restart** entities and visits are restored from the index. Alert cooldowns and dwell timers are not, so an incident in progress can alert a second time, and a loitering timer starts again.
- **The analyst, dashboard and summary of a live index cover the last 24 hours.** The read endpoints cover everything retained.
- **Accuracy is measured on simulated footage only.** Run it alongside your existing process first, and measure it on your own footage. It is not a certified alarm or flight-safety system.
