"""Spark Structured Streaming aggregator.

Reads two Kafka topics (exposures + conversions), joins them in a
short stateful window on (experiment_id, user_id), then emits *cumulative*
aggregates per (experiment_id, variant_id, window_end) into Postgres.

Why cumulative?
    The API's /results endpoint needs the full-experiment state, not
    per-window deltas. Writing cumulative sums means the API reads a
    single row per variant (the latest) without needing to aggregate
    on read. The trade-off is that the streaming job must carry a
    running total; we do that via stateful stream-stream join plus a
    running aggregate.

Checkpointing to /opt/checkpoints is mandatory — without it, any
restart rewinds all offsets and double-counts everything.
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
        .withWatermark("event_time", "10 minutes")
    )


def build_stream(spark: SparkSession, bootstrap: str, jdbc_url: str, jdbc_props: dict[str, str]) -> None:
    exposures = _read_topic(spark, bootstrap, "ab.exposures", EXPOSURE_SCHEMA)
    conversions = _read_topic(spark, bootstrap, "ab.conversions", CONVERSION_SCHEMA)

    # Left-join conversions onto exposures within a 30-minute window.
    # A missing conversion = 0; present = value.
    joined = exposures.alias("e").join(
        conversions.alias("c"),
        F.expr(
            """
            e.experiment_id = c.experiment_id
            AND e.user_id = c.user_id
            AND c.event_time BETWEEN e.event_time AND e.event_time + INTERVAL 30 MINUTES
            """
        ),
        how="leftOuter",
    ).select(
        F.col("e.experiment_id").alias("experiment_id"),
        F.col("e.variant_id").alias("variant_id"),
        F.col("e.event_time").alias("event_time"),
        F.coalesce(F.col("e.pre_covariate"), F.lit(0.0)).alias("x"),
        F.coalesce(F.col("c.value"), F.lit(0.0)).alias("y"),
    )

    # Tumbling 10-second windows per (experiment_id, variant_id).
    # foreachBatch below turns these *window-local* sums into cumulative
    # sums by adding them to whatever is already in Postgres.
    windowed = (
        joined.withWatermark("event_time", "10 minutes")
        .groupBy(
            F.window("event_time", "10 seconds").alias("w"),
            "experiment_id",
            "variant_id",
        )
        .agg(
            F.count("*").alias("d_exposures"),
            F.sum(F.when(F.col("y") > 0, 1).otherwise(0)).alias("d_conversions"),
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
                # Find previous cumulative row for this (experiment, variant).
                cur.execute(
                    """
                    SELECT exposures, conversions, sum_y, sum_y2, sum_x, sum_xy, sum_x2
                    FROM variant_stats
                    WHERE experiment_id = %s AND variant_id = %s
                    ORDER BY window_end DESC LIMIT 1
                    """,
                    (r["experiment_id"], r["variant_id"]),
                )
                prev = cur.fetchone()
                prev = prev or (0, 0, 0.0, 0.0, 0.0, 0.0, 0.0)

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
                        int(prev[0] + r["d_exposures"]),
                        int(prev[1] + r["d_conversions"]),
                        float(prev[2] + r["d_sum_y"]),
                        float(prev[3] + r["d_sum_y2"]),
                        float(prev[4] + r["d_sum_x"]),
                        float(prev[5] + r["d_sum_xy"]),
                        float(prev[6] + r["d_sum_x2"]),
                    ),
                )
            conn.commit()

    query = (
        windowed.writeStream.outputMode("append")
        .foreachBatch(upsert_cumulative)
        .option("checkpointLocation", "/opt/checkpoints/aggregator")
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
