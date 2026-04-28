# realtime-ab-platform

Streaming A/B-testing platform that runs on a laptop. Events flow
through Kafka (Redpanda) into a PySpark Structured Streaming job that
writes per-variant aggregates to Postgres. A FastAPI service serves
CUPED-adjusted lift estimates with always-valid mSPRT p-values,
confidence intervals, SRM alarms, and a sample-size calculator.
Prometheus and Grafana provide observability.

The implementation prioritizes legibility over scale. CUPED, mSPRT
(test plus always-valid CI), SRM, and power analysis are each a small
file under `src/stats/` with property-based tests. The streaming and
serving layers are real (Kafka + Spark + Postgres + FastAPI) but sized
for a laptop. Reference implementation, not a production system.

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

### CUPED: variance reduction via a pre-experiment covariate

Adjust `Y` (post-experiment metric) using `X` (pre-experiment covariate,
typically the same metric measured pre-launch):

```
Y_adj = Y - θ · (X - mean(X))
θ     = Cov(Y, X) / Var(X)
```

Var(Y_adj) = (1 − ρ²) · Var(Y). A covariate correlated 0.6 with the
outcome drops the required sample size by 36% for the same power.

### mSPRT: always-valid sequential testing

Given a Gaussian prior `delta ~ N(0, τ²)` under H1 and known/pooled
variance σ², the mixture likelihood ratio has a closed form. Reject H0
the moment `log(LR_n) > log(1/α)`. You can evaluate this at every
incoming event without inflating type-I error.

`test_peeking_preserves_alpha_under_h0` runs 200 Monte-Carlo simulations
of H0 with per-event peeking and checks that the empirical false-positive
rate stays at or below 2α.

### Always-valid confidence intervals

`/results` also returns `delta_ci_lower` / `delta_ci_upper`, the CI
dual to the mSPRT. It contains the effect sizes `δ₀` for which the
test of `H0: δ = δ₀` does not reject at level α. Closed form for the
Gaussian-prior case:

```
half-width = sqrt( 2v(v+τ²)/τ² · [log(1/α) + ½·log((v+τ²)/v)] ),  v = σ²/n_eff
```

Coverage holds under continuous monitoring, so it is safe to stop as
soon as the interval excludes zero. `test_ci_coverage_under_h0` runs
the Monte-Carlo dual of the alpha-preservation check.

### Power analysis: pre-experiment sample size

`required_sample_size()` and `POST /power` compute the per-arm sample
size needed to detect a given MDE at a given alpha and power. Two
metric families: `bernoulli` (baseline rate sets variance) and
`gaussian` (caller supplies variance). The `cuped_reduction` parameter
shrinks the required N by the variance-reduction factor.

### SRM: sample ratio mismatch alarm

If you designed 50/50 but observe 52/48 at n=10k, the allocation is
broken (assignment bug, bot filter leak, redirect issue). Chi-square
goodness-of-fit with a conservative α = 0.001 catches it early.

## Project layout

```
src/
  stats/           # CUPED, mSPRT (test + always-valid CI), SRM, power
  schema/          # Pydantic request/response + event models
  api/             # FastAPI: /assign, /results, /power, /metrics
  generator/       # synthetic traffic generator (confluent-kafka)
  streaming/       # PySpark Structured Streaming aggregator
sql/init.sql       # Postgres schema + seed experiment
grafana/           # Provisioned datasource + dashboard JSON
prometheus/        # Scrape config
tests/             # pytest stats engine + API integration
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

# 3. View results.
#    - Grafana dashboard: http://localhost:3000  (anon admin)
#    - Raw JSON:
make results
```

After about 90 seconds of load the mSPRT p-value should cross below 0.05
for `checkout_button_v1` and the `reject_h0` flag should flip to true.

### Reproducing an SRM alarm

The generator has a `--srm-bias` flag that force-assigns a fraction of
users to `control`, simulating a broken assignment path. To see the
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

## References

- Deng, Xu, Kohavi, Walker (2013), **CUPED**.
- Johari, Pekelis, Walsh (2015), **Always Valid Inference: Bringing
  Sequential Analysis to A/B Testing**.
- Howard, Ramdas, McAuliffe, Sekhon (2021), **Time-uniform,
  nonparametric, nonasymptotic confidence sequences**. Theoretical
  foundation for the always-valid CI dual to the mSPRT.
- Fabijan, Gupchup, Gustafson, Vermeer et al. (2019), **Diagnosing
  Sample Ratio Mismatch in Online Controlled Experiments**.
- Kohavi, Tang, Xu (2020), **Trustworthy Online Controlled
  Experiments**. Power analysis chapter behind `src/stats/power.py`.
