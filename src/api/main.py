from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest

from src.schema import (
    AssignRequest,
    AssignResponse,
    ExperimentResult,
    PowerRequest,
    PowerResponse,
)
from src.stats import required_sample_size

from .assign import assign_variant
from .db import close_pool, get_pool
from .results import compute_result

assignments_total = Counter(
    "ab_assignments_total",
    "Total variant assignments served by /assign.",
    ["experiment_id", "variant_id"],
)
lift_gauge = Gauge(
    "ab_lift",
    "Observed treatment-minus-control mean (delta_hat) per experiment.",
    ["experiment_id"],
)
pvalue_gauge = Gauge(
    "ab_msprt_pvalue",
    "Current always-valid mSPRT p-value per experiment.",
    ["experiment_id"],
)
srm_alarm_gauge = Gauge(
    "ab_srm_alarm",
    "1 if sample ratio mismatch is firing for this experiment, else 0.",
    ["experiment_id"],
)
ci_lower_gauge = Gauge(
    "ab_delta_ci_lower",
    "Always-valid CI lower bound for treatment - control mean.",
    ["experiment_id"],
)
ci_upper_gauge = Gauge(
    "ab_delta_ci_upper",
    "Always-valid CI upper bound for treatment - control mean.",
    ["experiment_id"],
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_pool()
    yield
    close_pool()


app = FastAPI(
    title="Realtime A/B Platform",
    description="Streaming experimentation with CUPED variance reduction, mSPRT sequential testing, and SRM detection.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/assign", response_model=AssignResponse)
def assign(req: AssignRequest) -> AssignResponse:
    pool = get_pool()
    try:
        variant = assign_variant(pool, req.experiment_id, req.user_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    assignments_total.labels(req.experiment_id, variant).inc()
    return AssignResponse(experiment_id=req.experiment_id, user_id=req.user_id, variant_id=variant)


@app.get("/results/{experiment_id}", response_model=ExperimentResult)
def results(experiment_id: str) -> ExperimentResult:
    pool = get_pool()
    try:
        res = compute_result(pool, experiment_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    lift_gauge.labels(experiment_id).set(res.delta_hat)
    pvalue_gauge.labels(experiment_id).set(res.msprt_p_value)
    srm_alarm_gauge.labels(experiment_id).set(1.0 if res.srm_alarm else 0.0)
    if res.delta_ci_lower is not None:
        ci_lower_gauge.labels(experiment_id).set(res.delta_ci_lower)
    if res.delta_ci_upper is not None:
        ci_upper_gauge.labels(experiment_id).set(res.delta_ci_upper)
    return res


@app.post("/power", response_model=PowerResponse)
def power(req: PowerRequest) -> PowerResponse:
    """Sample size for a target alpha and power.

    Given a baseline and an MDE (absolute or relative), returns the
    per-arm sample size needed to detect that effect at the given
    alpha and power. ``cuped_reduction`` (e.g. 0.36) shrinks the
    required N by the same factor.
    """
    try:
        res = required_sample_size(
            family=req.family,
            baseline=req.baseline,
            mde_absolute=req.mde_absolute,
            mde_relative=req.mde_relative,
            sigma2=req.sigma2,
            alpha=req.alpha,
            power=req.power,
            cuped_reduction=req.cuped_reduction,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    return PowerResponse(
        n_per_arm=res.n_per_arm,
        n_total=res.n_total,
        mde_absolute=res.mde_absolute,
        baseline=res.baseline,
        alpha=res.alpha,
        power=res.power,
        cuped_reduction=res.cuped_reduction,
    )


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
