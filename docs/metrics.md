# Metrics

`GET /metrics` returns Prometheus text exposition.

- `firefly_up` is 1 while the process is serving.
- `firefly_uptime_seconds` reports process uptime.
- `firefly_build_info{version="0.1.0"}` identifies the running version.
- `firefly_process_resident_memory_bytes` reports the API process resident set size.
- `firefly_http_requests_total` counts completed HTTP requests by method, path, and status.
- `firefly_http_request_duration_seconds_sum` and `_count` report request latency by path.

`GET /api/health` is a liveness probe. `GET /api/ready` returns 503 until the C++ core is loaded. `HEAD` on `/api/health`, `/api/ready`, and `/metrics` returns the same status with an empty body. `GET /api/ops` returns the same counters as JSON for the observatory. Every response includes `X-Request-ID`.

```powershell
curl http://127.0.0.1:8080/metrics
```
