from __future__ import annotations

import math
from datetime import datetime, timezone

from psycopg_pool import ConnectionPool

from src.schema import ExperimentResult, VariantSummary
from src.stats import (
    msprt_confidence_interval,
    msprt_log_likelihood_ratio,
    msprt_p_value,
    msprt_reject,
    srm_alarm,
    srm_pvalue,
)


def _fetch_experiment_config(pool: ConnectionPool, experiment_id: str):
    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT variants, traffic_split, alpha, tau
            FROM experiments WHERE experiment_id = %s
            """,
            (experiment_id,),
        )
        row = cur.fetchone()
        if row is None:
            raise KeyError(f"Unknown experiment: {experiment_id}")
    return row  # variants, traffic_split, alpha, tau


def _latest_variant_stats(pool: ConnectionPool, experiment_id: str):
    """Return the most recent cumulative aggregate per variant.

    The streaming job emits monotonically-increasing cumulative sums per
    (experiment_id, variant_id). We take the MAX(window_end) row per
    variant as the current state.
    """
    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT DISTINCT ON (variant_id)
                variant_id, exposures, conversions,
                sum_y, sum_y2, sum_x, sum_xy, sum_x2, window_end
            FROM variant_stats
            WHERE experiment_id = %s
            ORDER BY variant_id, window_end DESC
            """,
            (experiment_id,),
        )
        return cur.fetchall()


def compute_result(pool: ConnectionPool, experiment_id: str) -> ExperimentResult:
    variants, traffic_split, alpha, tau = _fetch_experiment_config(pool, experiment_id)
    tau2 = tau * tau
    rows = _latest_variant_stats(pool, experiment_id)
    stats_by_variant = {r[0]: r for r in rows}

    summaries: list[VariantSummary] = []
    exposures_per_variant: list[int] = []
    means: dict[str, float] = {}
    variances: dict[str, float] = {}
    for v in variants:
        r = stats_by_variant.get(v)
        if r is None:
            summaries.append(
                VariantSummary(
                    variant_id=v,
                    exposures=0,
                    conversions=0,
                    mean=0.0,
                    variance=0.0,
                )
            )
            exposures_per_variant.append(0)
            means[v] = 0.0
            variances[v] = 0.0
            continue
        _, exposures, conversions, sum_y, sum_y2, sum_x, sum_xy, sum_x2, _ = r
        mean = sum_y / exposures if exposures > 0 else 0.0
        # Sample variance (ddof=1 approximation via the usual identity).
        if exposures > 1:
            var = max(0.0, (sum_y2 - exposures * mean * mean) / (exposures - 1))
        else:
            var = 0.0
        # CUPED variance reduction estimate from pooled (X, Y) second moments.
        cuped_reduction = None
        cuped_mean = None
        if exposures > 1 and sum_x2 > 0.0:
            x_mean = sum_x / exposures
            var_x = max(0.0, (sum_x2 - exposures * x_mean * x_mean) / (exposures - 1))
            cov_xy = (sum_xy - exposures * x_mean * mean) / (exposures - 1)
            if var_x > 0.0 and var > 0.0:
                theta = cov_xy / var_x
                # Var(Y - theta X) = Var(Y) + theta^2 Var(X) - 2 theta Cov.
                var_adj = max(0.0, var + theta * theta * var_x - 2 * theta * cov_xy)
                cuped_reduction = max(0.0, 1.0 - var_adj / var) if var > 0 else 0.0
                cuped_mean = mean  # mean preserved under CUPED centering.

        summaries.append(
            VariantSummary(
                variant_id=v,
                exposures=int(exposures),
                conversions=int(conversions),
                mean=float(mean),
                variance=float(var),
                cuped_mean=float(cuped_mean) if cuped_mean is not None else None,
                cuped_variance_reduction=float(cuped_reduction) if cuped_reduction is not None else None,
            )
        )
        exposures_per_variant.append(int(exposures))
        means[v] = float(mean)
        variances[v] = float(var)

    # Pairwise delta against the first variant (treated as control).
    control = variants[0]
    treatment = variants[1] if len(variants) > 1 else variants[0]
    delta_hat = means[treatment] - means[control]
    n_c = next((s.exposures for s in summaries if s.variant_id == control), 0)
    n_t = next((s.exposures for s in summaries if s.variant_id == treatment), 0)
    # Pooled variance for the mSPRT, with a small floor so the test is defined
    # before either arm has accumulated enough exposures to estimate variance.
    pooled_var = (variances[control] + variances[treatment]) / 2.0
    sigma2 = max(pooled_var, 1e-6)

    if n_c > 0 and n_t > 0:
        log_lr = msprt_log_likelihood_ratio(delta_hat, n_c, n_t, sigma2, tau2)
        p_val = msprt_p_value(delta_hat, n_c, n_t, sigma2, tau2)
        reject = msprt_reject(delta_hat, n_c, n_t, sigma2, tau2, alpha=alpha)
        lo, hi = msprt_confidence_interval(delta_hat, n_c, n_t, sigma2, tau2, alpha=alpha)
        ci_lower = float(lo) if math.isfinite(lo) else None
        ci_upper = float(hi) if math.isfinite(hi) else None
    else:
        log_lr = 0.0
        p_val = 1.0
        reject = False
        ci_lower, ci_upper = None, None

    srm_p = srm_pvalue(exposures_per_variant, traffic_split) if sum(exposures_per_variant) > 0 else 1.0
    srm_flag = srm_alarm(exposures_per_variant, traffic_split) if sum(exposures_per_variant) > 0 else False

    return ExperimentResult(
        experiment_id=experiment_id,
        variants=summaries,
        delta_hat=float(delta_hat),
        msprt_log_lr=float(log_lr),
        msprt_p_value=float(p_val),
        delta_ci_lower=ci_lower,
        delta_ci_upper=ci_upper,
        reject_h0=bool(reject),
        srm_p_value=float(srm_p),
        srm_alarm=bool(srm_flag),
        as_of=datetime.now(tz=timezone.utc),
    )
