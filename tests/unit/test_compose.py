from pathlib import Path

import yaml

SERVICES = yaml.safe_load(
    (Path(__file__).parents[2] / "docker-compose.yml").read_text(encoding="utf-8")
)["services"]


def test_only_the_dashboard_and_the_model_server_are_open_to_the_network():
    """MLflow and Prefect have no login, and the API trusts X-Forwarded-For from any caller."""
    published = {n: s["ports"] for n, s in SERVICES.items() if "ports" in s}
    assert {"api", "minio", "mlflow", "prefect-server"} <= set(published)
    open_to_all = {n for n, ps in published.items() for p in ps if not p.startswith("127.0.0.1:")}
    assert open_to_all == {"ui", "serve"}
