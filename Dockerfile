FROM golang:1.26-bookworm AS proxy-builder

WORKDIR /src/cliproxy
COPY cliproxy/go.mod cliproxy/go.sum ./
RUN go mod download
COPY cliproxy/ ./
RUN CGO_ENABLED=1 GOOS=linux go build -buildvcs=false -ldflags="-s -w" -o /out/CLIProxyAPI ./cmd/server/

FROM python:3.12-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
RUN useradd --system --create-home --home-dir /var/lib/subjective_requests_ai --shell /usr/sbin/nologin requestsai

COPY --from=proxy-builder /out/CLIProxyAPI /usr/local/bin/CLIProxyAPI
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod 755 /entrypoint.sh && mkdir -p /var/lib/subjective_requests_ai/auths && chown -R requestsai:requestsai /var/lib/subjective_requests_ai /app

USER requestsai
EXPOSE 8080
ENTRYPOINT ["/entrypoint.sh"]
