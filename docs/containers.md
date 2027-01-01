# Containers

The image builds the React observatory, compiles the C++ extension, and serves both the API and the static UI from one process. Python packages other than PyTorch are installed from `constraints.txt`.

```powershell
docker compose up --build
```

Open `http://127.0.0.1:8080`. The container uses CPU PyTorch so it runs on a workstation without an NVIDIA GPU. CUDA kernels stay optional and are compiled only when the image is built with a CUDA toolkit.

The API listens on `0.0.0.0:8080` inside the container. `web/dist` is copied into the image so FastAPI can mount the observatory at `/`. Prometheus scrapes `GET /metrics` for process liveness and per-path request counters.

The image runs as the unprivileged `firefly` user and declares a Docker `HEALTHCHECK` that sends `HEAD /api/ready`. Compose restarts the service unless it is stopped and uses the same readiness probe. On SIGTERM the process drains in-flight requests for up to 15 seconds.

CI builds the image on every pull request and checks `/api/health`, `/api/ready`, `/metrics`, the observatory HTML, and the container health status.
