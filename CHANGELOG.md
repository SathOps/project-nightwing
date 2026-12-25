# Changelog

## 1.0.0

First public release.

**Added**

- `nightwing serve`: an HTTP service for live telemetry and frames, with API-key authentication, health probes, Prometheus metrics, recovery after a restart and a retention limit.
- `nightwing replay`, `nightwing check-config` and `nightwing --version`.
- Webhook delivery on a background thread, with retries.
- Container image, compose file, lockfile and CI.
- Structured logging (`NIGHTWING_LOG_FORMAT=json`).

**Fixed**

- A second run into an existing index overwrote its earlier alerts.
- Equally good entity matches were decided by Python's per-process set order, so noisy footage could give different alerts from run to run.
- Timestamps with a UTC offset were compared with site-local quiet hours without conversion.
- A misspelled rule type or zone was accepted and the rule never fired; configuration is now validated at startup.
- Malformed fields in a VLM's object list crashed the pipeline.
- A package installed from a wheel could not find its default configuration.
- The dashboard crashed on footage shorter than an hour, listened on all network interfaces, and loaded a font from Google.
