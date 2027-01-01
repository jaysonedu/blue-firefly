# syntax=docker/dockerfile:1

FROM node:20-bookworm AS web
WORKDIR /src/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-bookworm AS runtime
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml setup.py README.md LICENSE constraints.txt ./
COPY cpp ./cpp
COPY python ./python
COPY CMakeLists.txt ./
COPY --from=web /src/web/dist ./web/dist
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -c constraints.txt . \
    && useradd --create-home --uid 10001 firefly \
    && chown -R firefly:firefly /app
ENV PYTHONUNBUFFERED=1
ENV FIREFLY_LOG_FORMAT=json
USER firefly
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=25s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8080/api/ready', method='HEAD'))"
CMD ["firefly", "serve", "--host", "0.0.0.0", "--port", "8080"]
