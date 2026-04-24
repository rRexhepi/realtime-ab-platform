"""Spark Structured Streaming aggregator.

Reads two Kafka topics (exposures + conversions), unions them, then
emits cumulative aggregates per (experiment_id, variant_id) into
Postgres via foreachBatch.

## Why union instead of stream-stream join?

Spark's stream-stream join only emits output once the watermark crosses
each window's end time — which means "nothing shows up until traffic
keeps arriving." That's fine in production with a constant stream, but
terrible for a demo where you fire 3k events and then wait.

Using union + a single streaming aggregate with `outputMode("update")`
emits on every batch. The generator includes the same `pre_covariate`
in both event types, so the CUPED cross-term sum(x*y) is well-defined:

    exposures contribute (x, y=0) — so x*y = 0, y^2 = 0
    conversions contribute (x, y=1) — so x*y = x, y^2 = 1

Summed across all rows per variant you recover the usual estimators.

## Cumulative sums via foreachBatch

Each batch contains *window-local* partial sums. foreachBatch reads the
previous cumulative row per (experiment, variant), adds the delta, and
upserts. Always one row per (experiment, variant, window_end).

A checkpoint guards against replay — without it, any restart replays
Kafka from earliest and double-counts. CHECKPOINT_DIR is writable by
user 185 (see Dockerfile.spark).
"""

from __future__ import annotations

import os

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, StringType, StructField, StructType, TimestampType

EXPOSURE_SCHEMA = StructType(
    [
        StructField("experiment_id", StringType(), nullable=False),
        StructField("user_id", StringType(), nullable=False),
        StructField("variant_id", StringType(), nullable=False),
        StructField("event_time", TimestampType(), nullable=False),
        StructField("pre_covariate", DoubleType(), nullable=True),
    ]
)

CONVERSION_SCHEMA = StructType(
    [
        StructField("experiment_id", StringType(), nullable=False),
        StructField("user_id", StringType(), nullable=False),
        StructField("variant_id", StringType(), nullable=False),
        StructField("event_time", TimestampType(), nullable=False),
        StructField("value", DoubleType(), nullable=False),
        StructField("pre_covariate", DoubleType(), nullable=True),
    ]
)


def _read_topic(spark: SparkSession, bootstrap: str, topic: str, schema) -> DataFrame:
    raw = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", bootstrap)
        .option("subscribe", topic)
        .option("startingOffsets", "earliest")
        .option("failOnDataLoss", "false")
        .load()
    )
    return (
        raw.selectExpr("CAST(value AS STRING) as json")
        .select(F.from_json("json", schema).alias("e"))
        .select("e.*")
    )


def build_stream(spark: SparkSession, bootstrap: str, jdbc_url: str, jdbc_props: dict[str, str]) -> None:
    exposures = _read_topic(spark, bootstrap, "ab.exposures", EXPOSURE_SCHEMA).select(
        "experiment_id",
        "variant_id",
        "event_time",
        F.coalesce(F.col("pre_covariate"), F.lit(0.0)).alias("x"),
        F.lit(0.0).alias("y"),
        F.lit(1).alias("is_exposure"),
        F.lit(0).alias("is_conversion"),
    )

    conversions = _read_topic(spark, bootstrap, "ab.conversions", CONVERSION_SCHEMA).select(
        "experiment_id",
        "variant_id",
        "event_time",
        F.coalesce(F.col("pre_covariate"), F.lit(0.0)).alias("x"),
        F.col("value").alias("y"),
        F.lit(0).alias("is_exposure"),
        F.lit(1).alias("is_conversion"),
    )

    combined = exposures.unionByName(conversions).withWatermark("event_time", "10 minutes")

    windowed = (
        combined.groupBy(
            F.window("event_time", "10 seconds").alias("w"),
            "experiment_id",
            "variant_id",
        )
        .agg(
            F.sum("is_exposure").alias("d_exposures"),
            F.sum("is_conversion").alias("d_conversions"),
            F.sum("y").alias("d_sum_y"),
            F.sum(F.col("y") * F.col("y")).alias("d_sum_y2"),
            F.sum("x").alias("d_sum_x"),
            F.sum(F.col("x") * F.col("y")).alias("d_sum_xy"),
            F.sum(F.col("x") * F.col("x")).alias("d_sum_x2"),
        )
        .withColumn("window_end", F.col("w.end"))
        .drop("w")
    )

    def upsert_cumulative(batch_df: DataFrame, batch_id: int) -> None:  # pragma: no cover
        import psycopg

        rows = batch_df.collect()
        if not rows:
            return
        with psycopg.connect(jdbc_url) as conn, conn.cursor() as cur:
            for r in rows:
                cur.execute(
                    """
                    SELECT exposures, conversions, sum_y, sum_y2, sum_x, sum_xy, sum_x2
                    FROM variant_stats
                    WHERE experiment_id = %s AND variant_id = %s
                    ORDER BY window_end DESC LIMIT 1
                    """,
                    (r["experiment_id"], r["variant_id"]),
                )
                prev = cur.fetchone() or (0, 0, 0.0, 0.0, 0.0, 0.0, 0.0)
                cur.execute(
                    """
                    INSERT INTO variant_stats (
                        experiment_id, variant_id, window_end,
                        exposures, conversions, sum_y, sum_y2, sum_x, sum_xy, sum_x2
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (experiment_id, variant_id, window_end) DO UPDATE SET
                        exposures = EXCLUDED.exposures,
                        conversions = EXCLUDED.conversions,
                        sum_y = EXCLUDED.sum_y,
                        sum_y2 = EXCLUDED.sum_y2,
                        sum_x = EXCLUDED.sum_x,
                        sum_xy = EXCLUDED.sum_xy,
                        sum_x2 = EXCLUDED.sum_x2
                    """,
                    (
                        r["experiment_id"],
                        r["variant_id"],
                        r["window_end"],
                        int(prev[0] + (r["d_exposures"] or 0)),
                        int(prev[1] + (r["d_conversions"] or 0)),
                        float(prev[2] + (r["d_sum_y"] or 0.0)),
                        float(prev[3] + (r["d_sum_y2"] or 0.0)),
                        float(prev[4] + (r["d_sum_x"] or 0.0)),
                        float(prev[5] + (r["d_sum_xy"] or 0.0)),
                        float(prev[6] + (r["d_sum_x2"] or 0.0)),
                    ),
                )
            conn.commit()

    query = (
        windowed.writeStream.outputMode("update")
        .foreachBatch(upsert_cumulative)
        .option("checkpointLocation", os.environ.get("CHECKPOINT_DIR", "/tmp/spark-checkpoints"))
        .trigger(processingTime="5 seconds")
        .start()
    )
    query.awaitTermination()


def main() -> None:  # pragma: no cover
    bootstrap = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "redpanda:9092")
    pg_host = os.environ.get("POSTGRES_HOST", "postgres")
    pg_port = os.environ.get("POSTGRES_PORT", "5432")
    pg_db = os.environ.get("POSTGRES_DB", "ab")
    pg_user = os.environ.get("POSTGRES_USER", "ab")
    pg_pw = os.environ.get("POSTGRES_PASSWORD", "ab")
    jdbc_url = f"postgresql://{pg_user}:{pg_pw}@{pg_host}:{pg_port}/{pg_db}"

    spark = (
        SparkSession.builder.appName("ab-aggregator")
        .config(
            "spark.jars.packages",
            "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3",
        )
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    build_stream(spark, bootstrap, jdbc_url, {})


if __name__ == "__main__":
    main()
