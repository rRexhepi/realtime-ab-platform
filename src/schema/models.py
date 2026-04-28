from __future__ import annotations

from datetime import datetime
from typing import Literal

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
    # 14 days before the experiment started). Optional. If null, CUPED
    # is skipped for this row.
    pre_covariate: float | None = None


class ConversionEvent(BaseModel):
    experiment_id: str
    user_id: str
    variant_id: str
    event_time: datetime
    value: float = 1.0  # 0/1 for conversions, or revenue.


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
    # delta and p-value for the first variant ("control") vs the second.
    delta_hat: float
    msprt_log_lr: float
    msprt_p_value: float
    # Always-valid CI for delta. Safe to stop as soon as it excludes zero.
    # None on either side means insufficient data to bound that side.
    delta_ci_lower: float | None
    delta_ci_upper: float | None
    reject_h0: bool
    srm_p_value: float
    srm_alarm: bool
    as_of: datetime


class PowerRequest(BaseModel):
    family: Literal["bernoulli", "gaussian"]
    baseline: float | None = None
    mde_absolute: float | None = None
    mde_relative: float | None = None
    sigma2: float | None = None
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    power: float = Field(default=0.8, gt=0.0, lt=1.0)
    cuped_reduction: float = Field(default=0.0, ge=0.0, lt=1.0)


class PowerResponse(BaseModel):
    n_per_arm: int
    n_total: int
    mde_absolute: float
    baseline: float | None
    alpha: float
    power: float
    cuped_reduction: float
