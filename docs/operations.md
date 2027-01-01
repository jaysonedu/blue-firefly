# Operations

Unknown `/api/` paths return JSON 404 instead of the observatory HTML. A known path with the wrong method returns JSON 405 and an `Allow` header. `GET /docs` and `GET /openapi.json` publish the tagged OpenAPI surface for probes, catalog, collectives, simulation, training, kernels, planners, and traces. Set `FIREFLY_DOCS=0` to disable `/docs`, `/redoc`, and `/openapi.json` in production. The API separates liveness from readiness. `GET /api/health` returns immediately. `GET /api/ready` returns 503 until the C++ core is loaded, which is the signal a container orchestrator should use before sending traffic. `HEAD` on those probe paths, `/metrics`, and other GET routes returns the same status and headers with an empty body, which is what many load balancers send. The container healthcheck uses `HEAD /api/ready`. `GET /api/health` and `GET /api/ready` also report `version` and `uptime_seconds`. `GET /api/ops` returns a JSON snapshot of health, readiness, uptime, request counters, and mean latency by path. The observatory Ops tab polls that snapshot.

Every HTTP response carries `X-Request-ID` and a `Server-Timing: app;dur=` header with the request duration in milliseconds. Clients may supply the header; otherwise Firefly generates one. HTTP errors, validation failures, and unhandled errors return JSON with the same request id. Responses also set `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, a restrictive `Permissions-Policy`, and a same-origin Content Security Policy that still allows the observatory's inline styles and WebSocket connections. `/docs` and `/redoc` use a docs-only policy that also allows the Swagger UI and ReDoc assets those pages load. `FIREFLY_HSTS` defaults to off. Set it to `1` behind HTTPS to send `Strict-Transport-Security: max-age=31536000; includeSubDomains`.

`FIREFLY_CORS_ORIGINS` defaults to `*`. Set a comma-separated allow-list in production, for example `https://observatory.example`.

`FIREFLY_ALLOWED_HOSTS` is unset by default, so any Host header is accepted. Set a comma-separated allow-list in production, for example `observatory.example,127.0.0.1`. Requests with another Host header then return 400. Include `127.0.0.1` if the container healthcheck probes localhost.

```powershell
$env:FIREFLY_CORS_ORIGINS = "https://observatory.example"
firefly serve --host 0.0.0.0 --port 8080
```

`FIREFLY_RATE_LIMIT_PER_MIN` defaults to `0` (disabled). A positive value caps non-probe requests per client IP and returns 429 with `Retry-After: 60`. `FIREFLY_MAX_BODY_BYTES` defaults to 1,000,000 and returns 413 for larger `Content-Length` values.

`FIREFLY_LOG_FORMAT=json` emits one JSON object per log line. `FIREFLY_LOG_LEVEL` defaults to `INFO`. `FIREFLY_REQUEST_TIMEOUT_S` defaults to `0` (disabled); a positive value returns 504 when a non-probe request exceeds the budget.

`/ws/telemetry` answers `{"type":"ping"}` with `{"type":"pong"}`. `FIREFLY_WS_IDLE_TIMEOUT_S` defaults to `60`; an idle socket is closed with code 1001. Set the value to `0` to keep idle sockets open.

`firefly serve` logs startup and shutdown and gives in-flight requests 15 seconds to finish after SIGTERM. That is the drain window a container orchestrator should allow before SIGKILL.

`firefly serve` honors `X-Forwarded-For` and `X-Forwarded-Proto` from `127.0.0.1` by default. Set `FIREFLY_FORWARDED_ALLOW_IPS` to the reverse-proxy address or CIDR in production. Set `FIREFLY_PROXY_HEADERS=0` to ignore forwarded headers.

The observatory HTML is served with `Cache-Control: no-cache`. Hashed `/assets/` files are immutable for one year. Favicons and `/robots.txt` are cached for one day. `/robots.txt` allows the observatory and disallows `/api/`, `/metrics`, `/docs`, and `/redoc`. API responses are left uncached. Responses are gzip-compressed when the client sends `Accept-Encoding: gzip`.
