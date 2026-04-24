"""Synthetic traffic generator.

Simulates a 50/50 checkout-button experiment with:
  - Control conversion rate p_c = 0.12
  - Treatment conversion rate p_t = 0.135  (+1.5pp = +12.5% lift)
  - Pre-period covariate X ~ N(mu_user, 1) correlated 0.6 with Y
  - A tunable injected SRM bug (default off)

Calls /assign on the API for each new user (sticky buckets), then
publishes one exposure event and — with probability p — one conversion
event. This mirrors a real product's client SDK flow.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from datetime import datetime, timezone

import httpx
import numpy as np
from confluent_kafka import Producer


def _make_producer(bootstrap: str) -> Producer:
    return Producer(
        {
            "bootstrap.servers": bootstrap,
            "enable.idempotence": True,
            "acks": "all",
            "compression.type": "zstd",
            "linger.ms": 20,
            "batch.num.messages": 1000,
        }
    )


def _deliver(err, _msg):
    if err is not None:
        print(f"[generator] delivery failed: {err}")


def generate(
    api_url: str,
    bootstrap: str,
    exposures_topic: str,
    conversions_topic: str,
    experiment_id: str,
    n_users: int,
    rate: float,
    p_control: float,
    p_treatment: float,
    srm_bias: float,
) -> None:
    producer = _make_producer(bootstrap)
    rng = np.random.default_rng(int(time.time()))

    with httpx.Client(base_url=api_url, timeout=5.0) as client:
        for i in range(n_users):
            user_id = f"u{uuid.uuid4().hex[:12]}"

            # Optionally bias assignment to inject an SRM bug.
            if srm_bias > 0.0 and rng.random() < srm_bias:
                variant_id = "control"
            else:
                r = client.post(
                    "/assign",
                    json={"experiment_id": experiment_id, "user_id": user_id},
                )
                r.raise_for_status()
                variant_id = r.json()["variant_id"]

            # Correlated pre-period covariate.
            user_base = rng.normal(0.0, 1.0)
            pre_covariate = float(user_base + rng.normal(0.0, 0.5))

            # Conversion probability depends on variant + latent user quality.
            base_p = p_treatment if variant_id == "treatment" else p_control
            # Soft-clamp latent quality into the probability.
            p_effective = float(np.clip(base_p + 0.02 * user_base, 0.001, 0.999))
            converted = rng.random() < p_effective
            ts = datetime.now(tz=timezone.utc).isoformat()

            exposure = {
                "experiment_id": experiment_id,
                "user_id": user_id,
                "variant_id": variant_id,
                "event_time": ts,
                "pre_covariate": pre_covariate,
            }
            producer.produce(
                exposures_topic,
                key=user_id.encode(),
                value=json.dumps(exposure).encode(),
                on_delivery=_deliver,
            )

            if converted:
                conversion = {
                    "experiment_id": experiment_id,
                    "user_id": user_id,
                    "variant_id": variant_id,
                    "event_time": ts,
                    "value": 1.0,
                    "pre_covariate": pre_covariate,
                }
                producer.produce(
                    conversions_topic,
                    key=user_id.encode(),
                    value=json.dumps(conversion).encode(),
                    on_delivery=_deliver,
                )

            producer.poll(0)

            if rate > 0:
                time.sleep(1.0 / rate)
            if i % 500 == 0 and i > 0:
                producer.flush(5.0)
                print(f"[generator] sent {i}/{n_users}")

    producer.flush(10.0)
    print(f"[generator] done — {n_users} users")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-url", default=os.environ.get("API_URL", "http://api:8000"))
    parser.add_argument(
        "--bootstrap",
        default=os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "redpanda:9092"),
    )
    parser.add_argument("--exposures-topic", default="ab.exposures")
    parser.add_argument("--conversions-topic", default="ab.conversions")
    parser.add_argument("--experiment-id", default="checkout_button_v1")
    parser.add_argument("--n-users", type=int, default=20_000)
    parser.add_argument("--rate", type=float, default=200.0, help="events/sec (approx)")
    parser.add_argument("--p-control", type=float, default=0.12)
    parser.add_argument("--p-treatment", type=float, default=0.135)
    parser.add_argument(
        "--srm-bias",
        type=float,
        default=0.0,
        help="Probability of force-assigning control (simulates SRM bug). 0 = off.",
    )
    args = parser.parse_args()
    generate(
        args.api_url,
        args.bootstrap,
        args.exposures_topic,
        args.conversions_topic,
        args.experiment_id,
        args.n_users,
        args.rate,
        args.p_control,
        args.p_treatment,
        args.srm_bias,
    )


if __name__ == "__main__":
    main()
