# Security Policy

## Supported versions

Firefly is pre-1.0. Security fixes land on the latest `main` tip and the current stacked feature branches.

## Reporting a vulnerability

Please do not open a public GitHub issue for a suspected vulnerability.

Email the maintainer listed in the repository profile, or open a private GitHub security advisory on this repository. Include:

- The affected endpoint, CLI command, or container setting
- Steps to reproduce
- The impact you observed

You should receive an acknowledgement within a few days. Please give the maintainers time to ship a fix before public disclosure.

## Production hardening

The observatory is designed to run behind a reverse proxy. See [docs/operations.md](docs/operations.md) for:

- `FIREFLY_CORS_ORIGINS` and `FIREFLY_ALLOWED_HOSTS`
- `FIREFLY_DOCS=0` to disable `/docs`, `/redoc`, and `/openapi.json`
- `FIREFLY_HSTS=1` behind HTTPS
- Rate limits, body caps, request timeouts, and trusted forwarded headers
- Browser security headers, including a same-origin Content Security Policy

The container image runs as the unprivileged `firefly` user and probes `HEAD /api/ready`.
