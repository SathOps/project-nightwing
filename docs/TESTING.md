# Testing and validation

Validation happens at three levels:

1. **Unit and integration tests** (`pytest`): each stage in isolation, then the whole pipeline.
2. **Ground-truth evaluation** (`nightwing evaluate`): the simulator knows what every frame really contains, so the full pipeline is scored quantitatively, across random seeds and noise levels.
3. **Model checks**: real-model smoke tests (BLIP, Ollama VLM) and a scored question set for the analyst LLMs (`scripts/compare_llms.py`).

```bash
pytest                         # everything, including live-model tests
pytest -m "not models"         # no model weights needed; what CI runs
nightwing evaluate --seeds 10   # ground-truth metrics
```

## 1. Test suite

| File | What it covers |
|---|---|
| `test_parser.py` | caption to detections: make/model inference, clothing, plates, counts, negation ("no vehicles"), empty frames, IR and hedged captions, log-style captions ("Blue Ford F150 spotted at garage, 12:00." and "Time: 00:01, Location: Gate") |
| `test_site.py` | point-in-polygon, camera ground projection at several headings and pitches, lat/lon round trip, quiet hours across midnight, geofence |
| `test_tracker_rules.py` | same truck twice = one entity with two visits, partial descriptions, conflicting attributes, fragment consolidation, allow/watchlists; **"alert triggered at midnight"** (loitering message and severity), escalation, guard suppression, hallucination suppression, perimeter breach, repeat-vehicle message, cooldowns, sustained battery alert + escalation, docked drone ignored, geofence |
| `test_index_search.py` | every frame indexed with timestamp, **"show all truck events"**, time + place queries, alert queries, FTS fallback, entity lookup by description, time-phrase parsing across midnight, entity reassignment, stemming |
| `test_pipeline_e2e.py` | **"truck logged correctly"**, F150 visit times, every expected alert and nothing else, emergency responses, entity purity, latency budget, and the dynamic-input cases below |
| `test_memory_agent.py` | brief stays within its token budget, digests stored, one-sentence summary contains the key facts, follow-up questions, "what objects were in the video?", risk-ranked recommendations, grounding check, LangChain agent wiring (scripted model), hallucination flagging, LLM failure fallback, real-clip summary |
| `test_video.py` | keyframe selection skips static scenes, dHash robustness, lenient VLM JSON parsing (code fences, chatter), VLM objects to detections, DJI SRT telemetry, end-to-end video ingest with a fake VLM |
| `test_dashboard_3d.py` | 3D scene JSON: no basemap, no string props turned into JS expressions, hover points de-duplicated in flight paths (zero-length segments broke deck.gl's path geometry), riskiest flight segments drawn last |
| `test_dashboard_app.py` | The Streamlit app itself, run headless against a freshly built index: every tab renders without an exception, search handles each intent and an empty result, the analyst answers and keeps chat history, and a missing index shows an error instead of crashing |
| `test_service.py` | The HTTP service: the simulated day over HTTP gives the same alerts as the batch pipeline, retries are idempotent, authentication, bad and oversized input, restart recovery, retention, one service per index, webhook retries |
| `test_robustness.py` | Reused indexes, malformed VLM output, invalid configuration, UTC timestamps, retention, model selection, and identical alerts across processes |
| `test_scalability.py` (slow) | 30k frames: throughput floor and bounded brief |
| `test_models_live.py` (models) | BLIP caption on a real frame; qwen2.5-VL returns structured objects. Skipped when weights or Ollama are missing |

The LangChain agent is tested without an LLM by injecting a scripted chat model that returns a fixed sequence of messages (a tool call, then an answer). The tests assert on the tool the agent called, on what the agent sent to the model (the system prompt contains the situation brief, and the tool result contains the visit count) and on the final answer.

## 2. Dynamic inputs

Real telemetry and video links are messy. These scenarios are tested explicitly:

| Scenario | Test | Expected behaviour |
|---|---|---|
| Items delivered out of order | `test_shuffled_delivery_is_reordered` | watermark buffer restores order; alerts identical to clean run |
| Duplicate frames | `test_duplicate_frames_are_dropped` | dropped and counted |
| Telemetry missing entirely | `test_missing_telemetry_still_processes_frames` | frames still processed; zones come from captions; F150 still tracked |
| Captions without any location | `test_geo_projection_zones_captions_without_place` and the geo-only evaluation | zone derived from drone pose and gimbal |
| Garbage captions (empty, 5k chars, symbols) | `test_garbage_captions_do_not_crash` | no crash, no detections |
| Malformed VLM fields (`count: "several"`, lists, numbers) | `test_robustness.py` | coerced or dropped; the caption is still used |
| VLM hallucination (single frame, hedged) | `test_single_hallucinated_frame_does_not_alert` | indexed, not tracked, no alert |
| Docked drone with bad readings | `test_safety_rules_ignore_docked_drone` | safety rules only apply in flight |
| One-second telemetry glitch | `test_low_battery_needs_to_be_sustained_then_escalates` | needs 3 s sustained; escalates to critical below 15% |

## 3. Emergency responses

The scenario scripts four emergencies; each must produce a **critical** alert with a recommendation:

| Emergency | Fired at | Recommendation (abridged) |
|---|---|---|
| Smoke at the warehouse | 16:02:52 | call the fire service, keep the drone on station |
| Drone position jumps outside the geofence | 21:03:01 | trigger RTB, check GNSS health |
| Loiterer at the main gate for 10+ minutes | 00:06 (escalated from high at 00:01) | overwatch, spotlight + speaker, guard to verify |
| Person climbing the east fence | 02:33:32 | hold over the breach, notify security and police |

Plus high-severity flight safety: battery fault at 04:01 (RTB), link degradation at 20:01.

## 4. Ground-truth evaluation

`nightwing evaluate` re-runs the full scenario with fresh caption noise per seed and scores:

- **Detection** precision/recall/F1 per class: parsed detections vs actors truly in the camera footprint. Real but unscripted background objects (birds, a cat on the wall) are neither hits nor misses; hallucinations ("possibly a person...") count as false positives.
- **Zone accuracy** of matched detections.
- **Entity resolution**: entities per real actor (fragmentation), dominant-entity coverage, and purity.
- **Alerts** against the scenario's `expected_alerts` with a ±10-minute tolerance; escalations of a matched alert are not counted as extra.

### Results (10 seeds, default noise)

| Metric | Mean | Worst seed |
|---|---|---|
| Detection precision | 0.976 | 0.965 |
| Detection recall | 0.937 | 0.919 |
| Detection F1 | 0.956 | 0.948 |
| Zone accuracy | 1.000 | 0.999 |
| Entity purity | 1.000 | 1.000 |
| Entities per actor | 1.007 | 1.067 |
| Alert recall | 1.000 | 1.000 |
| Alert precision | 0.994 | 0.938 |
| Alert delay | 18 s | 19 s |

Default noise: 6% of visible objects missed, 15% attribute dropout (doubled in IR), 20% of captions without a location, 1.5% distractors, 75% of night frames in IR (no colour).

### Robustness to noisier captions (5 seeds each)

All noise rates multiplied by the factor shown:

| Noise | Detection F1 | Alert recall | Alert precision | Entities per actor |
|---|---|---|---|---|
| ×0 (clean) | 1.000 | 1.00 | 1.00 | 1.03 |
| ×1 | 0.959 | 1.00 | 0.99 | 1.00 |
| ×2 | 0.913 | 1.00 | 0.96 | 1.04 |
| ×3 | 0.869 | 1.00 | 0.91 | 1.09 |
| ×4 | 0.821 | 1.00 | 0.85 | 1.15 |

Recall holds because every scripted incident is seen over several frames; precision degrades because more attribute-less re-sightings become short-lived fragments that raise a duplicate after-hours alert before consolidation merges them. That is the failure mode I would rather have (a duplicate alert, not a missed intruder), and it is the first thing I would improve (section "Limitations" in the README).

### Geo-projection ablation

With `--zone-omit 1.0` no caption mentions a place, so zones come only from projecting the camera ray. Zone accuracy is **0.999** and alert recall stays at 1.0: telemetry fusion fully replaces location words.

## 5. Bugs the tests and evaluator caught

Writing the evaluator early paid for itself. Real defects it surfaced during development:

1. **Hedge words lowered confidence for the whole caption.** "A figure in a dark hoodie...; possibly a person..." dropped the real loiterer below the tracking threshold. Fixed by scoping hedges to their clause. Found by inspecting search results that contained untracked rows.
2. **Night-time IR fragmented the owner's car.** "A sedan" with no colour created new, non-allowlisted entities and false after-hours alerts. Fixed with stationary matching and periodic fragment consolidation (alert precision 0.88 to 1.0 on the reference seed).
3. **An exit seen after a coverage gap started a new visit.** The repeat-vehicle rule would then have fired on a single visit. Caught by `test_same_truck_twice_is_one_entity_with_two_visits`.
4. **The grounding check counted the model's own answer as evidence**, so it could never flag anything. Caught by `test_hallucinated_time_is_flagged`.
5. **qwen2.5:7b counted patrol sightings as entries** ("the F150 entered 4 times"). Fixed by changing the tool contract (sightings output now states that passes are not visits; the entity profile states the visit count explicitly) and adding a counting rule to the prompt. Verified with the scored question set.
6. **The grounding check missed an invented frame number** ("review frame #12345"). It only verified times of day; it now verifies frame references too (`test_invented_frame_number_is_flagged`).
7. **The VLM contradicted itself and echoed the prompt's schema on real footage.** Measured with `scripts/vlm_guard_stats.py`; handled by an output guard in the perceiver (`test_vlm_output_guard_rejects_echoes_and_contradictions`) and a revised prompt. On the full 93-keyframe footage the revised prompt cut schema echoes and contradictions from 9 to 0, but produced 31 zero-count placeholders (against 1), which the guard rejects.

Preparing the 1.0 release turned up more, each now pinned by a test:

8. **Alerts could differ between runs of the same footage.** Two entities that matched a detection equally well were picked in Python set order, which is random per process. Invisible at default noise; found when re-running the noise sweep gave a different precision at ×2.
9. **A second run into the same index overwrote earlier alerts**, because alert numbering restarted at 1.
10. **A misspelled rule type was accepted silently** and the rule never fired. Configuration is now validated at startup.
11. **UTC timestamps were judged against local quiet hours** without conversion.

## 6. Model evaluations

**Analyst question set** (`scripts/compare_llms.py`): ten questions asked in one conversation, each with the facts a correct answer must contain; "grounded" means every cited time and frame number appears in the evidence the model was given. The first run is kept in `results/llm_comparison_v1.*` and the current one in `results/llm_comparison.*`. Note that the offline analyst's routing was fixed against these same questions, so its score after the fixes is partly fitted to them. The local model varies between runs even at temperature 0: the recorded run scored 0.98, and a repeat with identical prompts before the 1.0 release scored 0.95 (it left the 03:30 SUV out of the night summary).

**VLM comparison** (`scripts/compare_vlms.py`): the same 12 keyframes (6 per clip) through BLIP+CLIP and qwen2.5-VL, with latency, caption length and output-guard statistics. The first-prompt run is kept in `results/vlm_comparison_prompt_v1.*`.
