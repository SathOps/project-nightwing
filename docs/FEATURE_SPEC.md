# Feature spec: Drone Security Analyst Agent

## Problem

A docked drone can patrol a property every 30 minutes, day and night, but nobody watches 24 hours of patrol footage. Property owners pay for the drone and still find out about the night's events from a broken lock the next morning. The footage needs an analyst: something that watches every frame, remembers what it has seen, raises the alarm when it matters and can answer questions afterwards.

## Value to the property owner

| Owner's question | What Nightwing gives them |
|---|---|
| "Is anything wrong right now?" | Alerts within seconds of the frame that shows it (mean delay 18 s over 10 seeds, most of it the two-frame confirmation and patrol timing), with severity and a concrete next step |
| "Who has been here today?" | A list of every vehicle and person seen, with visit counts and times ("Blue Ford F150, 2 visits: 08:01 and 17:30") |
| "Has that van been here before?" | Entity history across days via re-identification by colour, make, model, plate and clothing |
| "What happened last night?" | One-sentence summary plus a timeline of key events |
| "Show me every truck at the gate after 10 pm" | Plain-English search over every indexed frame |
| "Is the drone itself OK?" | Flight-safety alerts: battery, geofence, wind, GNSS, link quality, altitude ceiling |

In one sentence: **Nightwing turns patrol footage into an always-on security analyst that alerts in real time, remembers every visitor and answers questions about any moment of the day.**

## Users

- **Owner / facility manager.** Reads alerts and the daily summary, asks occasional questions.
- **Security guard / operator.** Acts on alerts, searches footage during an incident.
- **Installer.** Configures zones, quiet hours, allowlist/watchlist and rules per site.

## Key requirements

**R1. Real-time detection and alerting.**
- Process telemetry and frames as they arrive, tolerating late, duplicated or missing data.
- Raise security alerts (loitering, perimeter breach, after-hours presence, unknown vehicles, watchlist matches, repeat visitors, unattended objects, fire/smoke) and flight-safety alerts (battery, geofence, altitude, wind, GNSS, link).
- Alerts carry severity, location, time, evidence frames and a recommended action; duplicates are suppressed and worsening situations escalate.
- *Acceptance:* on the scripted 24-hour scenario every expected alert fires within 10 minutes of the scripted event (achieved: 15/15, mean delay 18 s over 10 seeds) and no unexpected alert fires (achieved on the reference seed; 0.994 precision over 10 noise seeds).

**R2. Logging with context and a searchable frame index.**
- Every frame is stored with timestamp, mission, drone pose, camera zone and caption; every detection with class, attributes, action, zone and resolved entity.
- Queries by time, object, attribute, place and free text, in plain English.
- *Acceptance:* "show all truck events" returns the F150's sightings and nothing else; queries stay interactive at 200k frames (achieved: 15-65 ms).

**R3. An analyst the owner can talk to.**
- Answers follow-up questions with conversation memory ("When was the second time?").
- Produces a one-sentence summary of any span of footage.
- Gives prioritised recommendations grounded in the day's alerts.
- Flags unsupported facts: times and frame numbers in answers are checked against the evidence the model was given.
- Works without internet or API keys (local model or offline mode).

## Non-goals

- Training or fine-tuning detection models.
- Face recognition or identifying individuals by name.
- Actuating the drone (dispatching it to an alert). Recommendations are produced; the closed loop is listed as future work.

## Success metrics

| Metric | Target | Measured (10 seeds) |
|---|---|---|
| Alert recall on scripted events | 100% | 100% |
| Alert precision | > 95% | 99.4% |
| Detection F1 from captions | > 0.9 | 0.956 |
| Zone accuracy | > 95% | 100% (99.9% with geo-projection only) |
| Entity purity (no mixed identities) | 100% | 100% |
| Hot-path latency p95 | < 100 ms | 0.13 ms |
| Agent context size vs footage length | flat | 1,165 tokens at 11 h, 1,130 at 222 h |
