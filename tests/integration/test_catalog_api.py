import uuid

import pytest

from automl_forge.core import registry
from automl_forge.core.registry import all_plugins

pytestmark = pytest.mark.integration
PASSWORD = "a-long-enough-pass"


@pytest.fixture
def user(client):
    email = f"{uuid.uuid4().hex[:10]}@example.com"
    client.post("/api/v1/auth/register", json={"email": email, "password": PASSWORD})
    tokens = client.post("/api/v1/auth/login", json={"email": email, "password": PASSWORD}).json()
    return {"Authorization": f"Bearer {tokens['access_token']}"}


def test_catalog_requires_auth(client):
    assert client.get("/api/v1/algorithms").status_code == 401
    assert client.get("/api/v1/metrics").status_code == 401


def test_algorithms_are_filtered_per_task_type(client, user):
    def keys(task=None):
        params = {"task_type": task} if task else {}
        r = client.get("/api/v1/algorithms", params=params, headers=user)
        assert r.status_code == 200
        return {a["key"] for a in r.json()}

    assert keys() == {p.key for p in all_plugins()}
    assert "ridge" in keys("regression") and "logistic_regression" not in keys("regression")
    assert "logistic_regression" in keys("binary") and "elastic_net" not in keys("binary")
    assert keys("binary") == keys("multiclass") and "naive_bayes" in keys("binary")
    assert keys("regression") == {p.key for p in registry.for_task("regression")}


def test_algorithm_entries_have_the_documented_fields(client, user):
    items = client.get("/api/v1/algorithms", params={"task_type": "binary"}, headers=user).json()
    lr = next(a for a in items if a["key"] == "logistic_regression")
    assert lr == {
        "key": "logistic_regression",
        "display_name": "Logistic Regression",
        "task_types": ["binary", "multiclass"],
        "speed": "fast",
        "interpretability": "high",
        "needs_scaling": True,
        "supports_class_weight": True,
        "max_train_rows": None,
        "explainer": "LINEAR",
        "description": "Linear baseline, very interpretable",
        "recommended": True,
    }
    svm = next(a for a in items if a["key"] == "svm")
    assert svm["max_train_rows"] == 20000 and svm["recommended"] is False
    assert {a["key"] for a in items if a["recommended"]} == set(
        registry.RECOMMENDED["classification"]
    )


def test_recommended_follows_the_task_type(client, user):
    reg = client.get("/api/v1/algorithms", params={"task_type": "regression"}, headers=user).json()
    assert {a["key"] for a in reg if a["recommended"]} == set(registry.RECOMMENDED["regression"])


def test_unknown_task_type_is_rejected(client, user):
    assert (
        client.get(
            "/api/v1/algorithms", params={"task_type": "clustering"}, headers=user
        ).status_code
        == 422
    )
    assert (
        client.get("/api/v1/metrics", params={"task_type": "clustering"}, headers=user).status_code
        == 422
    )


def test_metrics_per_task_type(client, user):
    def get(task=None):
        params = {"task_type": task} if task else {}
        r = client.get("/api/v1/metrics", params=params, headers=user)
        assert r.status_code == 200
        return r.json()

    binary = get("binary")
    assert [m["key"] for m in binary] == [
        "roc_auc", "pr_auc", "f1", "accuracy", "balanced_accuracy", "precision", "recall", "mcc", "log_loss",
    ]  # fmt: skip
    assert [m["key"] for m in binary if m["is_default_for"]] == ["roc_auc"]
    assert next(m for m in binary if m["key"] == "log_loss")["greater_is_better"] is False
    assert [m["key"] for m in get("regression")] == ["rmse", "mae", "r2", "medae", "mape"]
    assert next(m for m in get("multiclass") if m["is_default_for"])["key"] == "f1_macro"
    everything = [m["key"] for m in get()]
    assert len(everything) == len(set(everything)) == 17
