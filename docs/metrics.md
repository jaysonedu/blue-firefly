# Metrics

`GET /metrics` returns Prometheus text exposition.

- `firefly_up` is 1 while the process is serving.
- `firefly_http_requests_total` counts completed HTTP requests by method, path, and status.

```powershell
curl http://127.0.0.1:8080/metrics
```
