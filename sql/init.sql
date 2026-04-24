-- Streaming A/B-testing platform schema.
-- Written by the Spark Structured Streaming aggregator via foreachBatch.

CREATE TABLE IF NOT EXISTS experiments (
    experiment_id   TEXT PRIMARY KEY,
    description     TEXT,
    variants        TEXT[] NOT NULL,        -- e.g., {'control','treatment'}
    traffic_split   REAL[] NOT NULL,        -- expected allocation, e.g., {0.5,0.5}
    metric_name     TEXT NOT NULL,
    started_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    alpha           REAL NOT NULL DEFAULT 0.05,
    tau             REAL NOT NULL DEFAULT 0.05
);

-- Rolling aggregates per experiment × variant, updated by the streaming job.
CREATE TABLE IF NOT EXISTS variant_stats (
    experiment_id   TEXT NOT NULL,
    variant_id      TEXT NOT NULL,
    window_end      TIMESTAMPTZ NOT NULL,
    exposures       BIGINT NOT NULL,
    conversions     BIGINT NOT NULL,
    sum_y           DOUBLE PRECISION NOT NULL,   -- sum of metric values (for mean)
    sum_y2          DOUBLE PRECISION NOT NULL,   -- sum of squares (for variance)
    sum_x           DOUBLE PRECISION NOT NULL,   -- sum of pre-period covariate (CUPED)
    sum_xy          DOUBLE PRECISION NOT NULL,   -- sum of X*Y (CUPED θ estimator)
    sum_x2          DOUBLE PRECISION NOT NULL,   -- sum of X^2 (CUPED θ estimator)
    PRIMARY KEY (experiment_id, variant_id, window_end)
);

CREATE INDEX IF NOT EXISTS variant_stats_latest_idx
    ON variant_stats (experiment_id, variant_id, window_end DESC);

-- Assignment log — populated by /assign. Kept small / sampled.
CREATE TABLE IF NOT EXISTS assignments (
    experiment_id   TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    variant_id      TEXT NOT NULL,
    assigned_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (experiment_id, user_id)
);

-- Seed one experiment so the demo has something to show immediately.
INSERT INTO experiments (experiment_id, description, variants, traffic_split, metric_name, alpha, tau)
VALUES (
    'checkout_button_v1',
    'Green vs. blue checkout button — does the green variant lift conversion?',
    ARRAY['control', 'treatment'],
    ARRAY[0.5, 0.5],
    'conversion',
    0.05,
    0.05
)
ON CONFLICT (experiment_id) DO NOTHING;
