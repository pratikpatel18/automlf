import pytest
from pydantic import ValidationError

from automl_forge.common.config import Settings


def test_local_allows_placeholders():
    assert Settings(_env_file=None, app_env="local").secret_key.startswith("change-me")


def test_prod_rejects_placeholder_secrets():
    with pytest.raises(ValidationError, match="secret_key"):
        Settings(_env_file=None, app_env="prod")


def test_prod_rejects_short_secret_key():
    real = {
        k: "x" * 20
        for k in (
            "demo_password",
            "postgres_superuser_password",
            "automl_db_password",
            "s3_secret_key",
        )
    }
    with pytest.raises(ValidationError, match="48 characters"):
        Settings(_env_file=None, app_env="prod", secret_key="x" * 47, **real)


def test_prod_accepts_real_secrets():
    real = {
        k: "x" * 48
        for k in (
            "secret_key",
            "demo_password",
            "postgres_superuser_password",
            "automl_db_password",
            "s3_secret_key",
        )
    }
    assert Settings(_env_file=None, app_env="prod", **real).app_env == "prod"


def test_database_url_escapes_special_chars():
    url = Settings(_env_file=None, automl_db_password="p@ss/word").database_url
    assert url.password == "p@ss/word"
    assert "p%40ss" in url.render_as_string(hide_password=False)
