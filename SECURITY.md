# Security

## Reporting a vulnerability

Please report it privately through **Security → Report a vulnerability** on the GitHub repository, not in a public issue. Include the version, what an attacker could do and how to reproduce it. This is a personal project maintained in spare time: expect a first reply within about a week. Fixes go to the latest version only.

## Scope

In scope: authentication bypass, access to the index or files through the API, crashes or data loss caused by crafted telemetry, captions, video or model output, and leaked keys in logs.

Known and documented, not vulnerabilities: the dashboard has no login, the service speaks plain HTTP, and one API key grants full access. [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md#security-checklist) explains how to deploy around these.
