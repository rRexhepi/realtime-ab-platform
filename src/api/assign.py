from __future__ import annotations

import hashlib

from psycopg_pool import ConnectionPool


def _deterministic_bucket(experiment_id: str, user_id: str) -> float:
    """Stable uniform bucket in [0, 1) from hashing experiment + user.

    Same user always lands in the same variant (sticky assignment),
    which is critical for any longitudinal metric.
    """
    h = hashlib.sha256(f"{experiment_id}::{user_id}".encode()).digest()
    # First 8 bytes as unsigned int → float in [0, 1).
    n = int.from_bytes(h[:8], "big")
    return n / 2**64


def assign_variant(pool: ConnectionPool, experiment_id: str, user_id: str) -> str:
    """Return the variant the user should see. Sticky across repeated calls."""
    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT variants, traffic_split FROM experiments WHERE experiment_id = %s",
            (experiment_id,),
        )
        row = cur.fetchone()
        if row is None:
            raise KeyError(f"Unknown experiment: {experiment_id}")
        variants, traffic_split = row
        bucket = _deterministic_bucket(experiment_id, user_id)
        total = sum(traffic_split)
        cumulative = 0.0
        chosen = variants[-1]
        for v, w in zip(variants, traffic_split, strict=True):
            cumulative += w / total
            if bucket < cumulative:
                chosen = v
                break
        cur.execute(
            """
            INSERT INTO assignments (experiment_id, user_id, variant_id)
            VALUES (%s, %s, %s)
            ON CONFLICT (experiment_id, user_id) DO NOTHING
            """,
            (experiment_id, user_id, chosen),
        )
    return chosen
