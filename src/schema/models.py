from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class AssignRequest(BaseModel):
    experiment_id: str = Field(..., min_length=1, max_length=128)
    user_id: str = Field(..., min_length=1, max_length=128)


class AssignResponse(BaseModel):
    experiment_id: str
    user_id: str
    variant_id: str


class ExposureEvent(BaseModel):
    experiment_id: str
    user_id: str
    variant_id: str
    event_time: datetime
    # Pre-period covariate for CUPED (e.g., user's conversion rate in the
    # 14 days before the experiment started). Optional — if null, CUPED
    # is skipped for this row.
    pre_covariate: float | None = None


class ConversionEvent(BaseModel):
    experiment_id: str
    user_id: str
    variant_id: str
    event_time: datetime
    value: float = 1.0  # binary conversion by default; use 0/1 or revenue.


class VariantSummary(BaseModel):
    variant_id: str
    exposures: int
    conversions: int
    mean: float
    variance: float
    cuped_mean: float | None = None
    cuped_variance_reduction: float | None = None


class ExperimentResult(BaseModel):
    experiment_id: str
    variants: list[VariantSummary]
    # Against the first variant ("control"): delta and always-valid p-value.
    delta_hat: float
    msprt_log_lr: float
    msprt_p_value: float
    reject_h0: bool
    srm_p_value: float
    srm_alarm: bool
    as_of: datetime
