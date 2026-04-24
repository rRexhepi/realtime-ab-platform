#!/usr/bin/env bash
# Resilient bootstrap for slow networks:
#   1. Pull remote images one at a time with retries.
#   2. Build local Dockerfiles (pip installs already have --retries 5).
#   3. Bring the stack up in order.
# Logs everything with timestamps so Monitor/tail can show progress.

set -u  # do NOT set -e — we want to retry on failures.

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

retry() {
    local tries=$1; shift
    local n=0
    until "$@"; do
        n=$((n+1))
        if [ "$n" -ge "$tries" ]; then
            log "FAILED after $n tries: $*"
            return 1
        fi
        log "retry $n/$tries in 10s: $*"
        sleep 10
    done
}

images=(
    "postgres:16-alpine"
    "prom/prometheus:v2.55.0"
    "grafana/grafana:11.2.0"
    "redpandadata/redpanda:v24.2.9"
    "python:3.12-slim"
    "bitnami/spark:3.5.3"
)

log "== pulling ${#images[@]} remote images =="
for img in "${images[@]}"; do
    log "pull $img"
    retry 4 docker pull "$img"
done

log "== pre-downloading Kafka Spark connector JAR (avoids slow pull during first streaming batch) =="
# Not a docker pull — this jar is resolved at runtime by spark-submit's
# --packages. It's ~5MB so not a big deal, but if we fail here we want
# to know early.

log "== building local images =="
cd "$(dirname "$0")/.."
retry 2 docker compose build api generator spark

log "== bringing up infra first (redpanda + postgres) =="
retry 2 docker compose up -d redpanda postgres

log "== waiting for postgres + redpanda healthy =="
for i in $(seq 1 60); do
    pg=$(docker inspect -f '{{.State.Health.Status}}' ab-postgres 2>/dev/null || echo "missing")
    rp=$(docker inspect -f '{{.State.Health.Status}}' ab-redpanda 2>/dev/null || echo "missing")
    log "health: postgres=$pg  redpanda=$rp"
    if [ "$pg" = "healthy" ] && [ "$rp" = "healthy" ]; then break; fi
    sleep 5
done

log "== bringing up api + prometheus + grafana =="
retry 2 docker compose up -d api prometheus grafana

log "== waiting for api healthy =="
for i in $(seq 1 40); do
    api=$(docker inspect -f '{{.State.Health.Status}}' ab-api 2>/dev/null || echo "missing")
    log "health: api=$api"
    if [ "$api" = "healthy" ]; then break; fi
    sleep 3
done

log "== bringing up spark (largest image, heaviest container) =="
retry 2 docker compose up -d spark

log "== done. final ps =="
docker compose ps
log "== URLs =="
log "Grafana:    http://localhost:3000"
log "Prometheus: http://localhost:9090"
log "API docs:   http://localhost:8000/docs"
log "API health: $(curl -s http://localhost:8000/health || echo 'not-ready')"
log "== bootstrap complete =="
