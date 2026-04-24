from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    kafka_bootstrap_servers: str = "redpanda:9092"
    kafka_topic_exposures: str = "ab.exposures"
    kafka_topic_conversions: str = "ab.conversions"

    postgres_host: str = "postgres"
    postgres_port: int = 5432
    postgres_db: str = "ab"
    postgres_user: str = "ab"
    postgres_password: str = "ab"

    api_host: str = "0.0.0.0"
    api_port: int = 8000

    default_alpha: float = 0.05
    default_tau: float = 0.05
    srm_alpha: float = 0.001

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    def postgres_dsn(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


settings = Settings()
