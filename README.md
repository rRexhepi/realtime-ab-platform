# realtime-ab-platform

A streaming A/B-testing platform you can run on a laptop. Events hit
**Kafka (Redpanda)**, a **PySpark Structured Streaming** job turns them
into per-variant aggregates in **Postgres**, and a **FastAPI** service
exposes always-valid lift estimates with **CUPED** variance reduction,
**mSPRT** sequential testing, and **SRM** alarms. Everything is scraped
into **Prometheus** and visualized in **Grafana**.

> **Status:** portfolio project. Runs end-to-end with `make up && make load`.
> Tests verify the statistical guarantees — including a Monte-Carlo
> check that continuous peeking under the null preserves α.

---

## Why does this exist?

Most A/B tools teach one of two lessons well but botch the other:

- **"Just run t-tests at the end"** — easy to build, but discards half
  the data's information (variance reduction) and leaks type-I error
  the moment a PM peeks early.
- **"Magic sequential engine"** — valid, but opaque. Nobody can
  explain *why* it's safe to peek, or *how* the variance reduction works.

This platform implements both layers from first principles so you can
read the math in `src/stats/` and watch the tests pass. It is not a
production system; it is a working reference implementation with the
same three primitives that LinkedIn, Netflix, and Optimizely run on.

## Architecture

```mermaid
flowchart LR
    subgraph client[Client side]
        GEN["Synthetic generator<br/>(confluent-kafka)"]
    end
    subgraph kafka[Event bus]
        T1[("ab.exposures")]
        T2[("ab.conversions")]
    end
    subgraph spark[Stream processing]
        AGG["PySpark Structured Streaming<br/>stream-stream join +<br/>10s tumbling window +<br/>cumulative upsert"]
    end
    subgraph pg[Warehouse]
        PG[("Postgres<br/>variant_stats")]
    end
    subgraph api[API]
        ASSIGN["FastAPI /assign<br/>(sticky SHA-256 bucket)"]
        RESULTS["FastAPI /results<br/>CUPED + mSPRT + SRM"]
        METRICS["/metrics (Prometheus)"]
    end
    subgraph obs[Observability]
        PROM["Prometheus"]
        GRAF["Grafana"]
    end

    GEN -->|POST /assign| ASSIGN
    GEN -->|publish| T1
    GEN -->|publish| T2
    T1 --> AGG
    T2 --> AGG
    AGG -->|foreachBatch upsert| PG
    RESULTS --> PG
    METRICS --> PROM
    PROM --> GRAF
```

## Statistical guarantees

### CUPED — variance reduction via a pre-experiment covariate

Adjust `Y` (post-experiment metric) using `X` (pre-experiment covariate,
typically the same metric measured pre-launch):

```
Y_adj = Y - θ · (X - mean(X))
θ     = Cov(Y, X) / Var(X)
```

Var(Y_adj) = (1 − ρ²) · Var(Y). If your covariate correlates 0.6 with
the outcome, sample size drops 36% for the same power. Implemented in
`src/stats/cuped.py` with a test that recovers the known slope from
simulated data.

### mSPRT — always-valid sequential testing

Given a Gaussian prior `delta ~ N(0, τ²)` under H1 and known/pooled
variance σ², the mixture likelihood ratio has a closed form. Reject H0
the moment `log(LR_n) > log(1/α)`. You can evaluate this at every
incoming event without inflating type-I error.

The test in `tests/test_msprt.py::test_peeking_preserves_alpha_under_h0`
runs 200 Monte-Carlo simulations of H0 with per-event peeking and
checks that the empirical false-positive rate stays ≤ 2α. Implemented
in `src/stats/msprt.py`.

### SRM — sample ratio mismatch alarm

If you designed 50/50 but observe 52/48, something is broken (assignment
bug, bot filter leak, redirect issue). Chi-square goodness-of-fit with a
conservative α = 0.001 catches it early. Implemented in `src/stats/srm.py`.

## Project layout

```
src/
  stats/           # CUPED, mSPRT, SRM — pure numpy/scipy, fully unit-tested
  schema/          # Pydantic request/response + event models
  api/             # FastAPI: /assign, /results, /metrics
  generator/       # synthetic traffic generator (confluent-kafka)
  streaming/       # PySpark Structured Streaming aggregator
sql/init.sql       # Postgres schema + seed experiment
grafana/           # Provisioned datasource + dashboard JSON
prometheus/        # Scrape config
tests/             # pytest — stats + API
Dockerfile.api Dockerfile.spark Dockerfile.generator
docker-compose.yaml Makefile
```

## Quickstart

```bash
# 1. Bring the stack up.
make up
make dashboards   # prints Grafana / Prometheus / API URLs

# 2. Start the synthetic traffic generator (20k users, ~200 events/sec,
#    +1.5pp real lift injected for the treatment variant).
make load

# 3. Watch the math work in real time.
#    - Grafana dashboard: http://localhost:3000  (anon admin)
#    - Raw results:
make results
```

After about 90 seconds of load the mSPRT p-value should cross below 0.05
for `checkout_button_v1` and the `reject_h0` flag should flip to true.

### Reproducing an SRM alarm

The generator has a `--srm-bias` flag that force-assigns a fraction of
users to `control`, simulating a classic assignment bug. To see the
alarm fire:

```bash
docker compose run --rm generator \
  python -m src.generator.events \
  --n-users 5000 --rate 400 --srm-bias 0.05
```

Within a minute, `ab_srm_alarm{experiment_id="checkout_button_v1"} == 1`
and the Grafana panel turns red.

## Running the tests locally (no Docker)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
make test
```

The stats tests require only `numpy`, `scipy`, and `pytest`.

## What this project does *not* try to do

- Multi-armed bandits / Thompson sampling
- Multiple-testing correction across dozens of metrics
- User identity resolution across devices
- Compliance (GDPR, DSA) or privacy-preserving aggregation

Those are all real production problems but they're orthogonal to the
core "can I detect a real lift in streaming data without lying to
myself" loop, which is what this codebase is about.

## References

- Deng, Xu, Kohavi, Walker (2013), **CUPED**.
- Johari, Pekelis, Walsh (2015), **Always Valid Inference: Bringing
  Sequential Analysis to A/B Testing**.
- Fabijan, Gupchup, Gustafson, Vermeer et al. (2019), **Diagnosing
  Sample Ratio Mismatch in Online Controlled Experiments**.
