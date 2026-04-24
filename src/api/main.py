from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest

from src.schema import AssignRequest, AssignResponse, ExperimentResult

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
    return res


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
