from functools import lru_cache
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL


class Settings(BaseSettings):
    """Reads .env / environment (DEPLOYMENT.md §2). Unknown variables are ignored."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: Literal["local", "ci", "prod"] = "local"
    secret_key: str = "change-me"
    access_token_minutes: int = 15
    refresh_token_days: int = 7
    cors_origins: str = "http://localhost:8501"
    max_upload_mb: int = 200
    max_rows: int = 1_000_000
    max_cols: int = 500
    light_profile_sample_rows: int = 100_000
    max_active_jobs_per_user: int = 2
    max_parallel_trainers: int = 2
    demo_password: str = "change-me-demo"

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_superuser_password: str = "change-me"
    automl_db: str = "automl"
    automl_db_user: str = "automl_app"
    automl_db_password: str = "change-me"

    s3_endpoint_url: str = "http://localhost:9000"
    s3_public_endpoint_url: str = "http://localhost:9000"
    s3_access_key: str = "automl-app"
    s3_secret_key: str = "change-me-long"
    s3_bucket_datasets: str = "datasets"
    s3_bucket_artifacts: str = "artifacts"
    s3_bucket_exports: str = "exports"
    s3_bucket_mlflow: str = "mlflow"
    presigned_url_seconds: int = 600

    mlflow_tracking_uri: str = "http://localhost:5000"
    prefect_api_url: str = "http://localhost:4200/api"

    serve_url: str = "http://localhost:8100"  # where the API reaches the model server
    serve_public_url: str = "http://localhost:8100"  # what a client is told to call
    serve_cache_size: int = 4  # models kept in memory by the model server
    max_deployments_per_user: int = 5

    @model_validator(mode="after")
    def _no_placeholder_secrets_in_prod(self) -> "Settings":
        if self.app_env == "prod":
            bad = [k for k, v in self if isinstance(v, str) and v.startswith("change-me")]
            if bad:
                raise ValueError(f"Placeholder secrets not allowed in prod: {', '.join(bad)}")
            if len(self.secret_key) < 48:
                raise ValueError("secret_key must be at least 48 characters in prod")
        return self

    @property
    def database_url(self) -> URL:
        return URL.create(
            "postgresql+psycopg",
            username=self.automl_db_user,
            password=self.automl_db_password,
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.automl_db,
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
