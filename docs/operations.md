# Operations

The API separates liveness from readiness. `GET /api/health` returns immediately. `GET /api/ready` returns 503 until the C++ core is loaded, which is the signal a container orchestrator should use before sending traffic.

Every HTTP response carries `X-Request-ID`. Clients may supply the header; otherwise Firefly generates one. Unhandled errors return JSON with the same request id.

`FIREFLY_CORS_ORIGINS` defaults to `*`. Set a comma-separated allow-list in production, for example `https://observatory.example`.

```powershell
$env:FIREFLY_CORS_ORIGINS = "https://observatory.example"
firefly serve --host 0.0.0.0 --port 8080
```

`FIREFLY_RATE_LIMIT_PER_MIN` defaults to `0` (disabled). A positive value caps non-probe requests per client IP and returns 429 with `Retry-After: 60`. `FIREFLY_MAX_BODY_BYTES` defaults to 1,000,000 and returns 413 for larger `Content-Length` values.
