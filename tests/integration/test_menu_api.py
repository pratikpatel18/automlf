import uuid
from pathlib import Path

import pytest
from sqlalchemy import select

from automl_forge.db.models import Dataset
from automl_forge.storage.s3 import S3Storage

pytestmark = pytest.mark.integration
PASSWORD = "a-long-enough-pass"
TELCO = Path("sample_data/telco_churn.csv")


def _login(client):
    email = f"{uuid.uuid4().hex[:10]}@example.com"
    client.post("/api/v1/auth/register", json={"email": email, "password": PASSWORD})
    tokens = client.post("/api/v1/auth/login", json={"email": email, "password": PASSWORD}).json()
    return {"Authorization": f"Bearer {tokens['access_token']}"}


@pytest.fixture
def user(client):
    return _login(client)


@pytest.fixture(autouse=True)
def _remove_stored_objects(db, settings):
    yield
    s3 = S3Storage(settings)
    for ds in db.scalars(select(Dataset)):
        for key in (ds.raw_key, ds.parquet_key):
            s3.delete("datasets", key)


@pytest.fixture
def telco(client, user):
    r = client.post(
        "/api/v1/datasets", headers=user, files={"file": ("telco.csv", TELCO.read_bytes())}
    )
    assert r.status_code == 201, r.text
    return r.json()["id"]


def fields(menu):
    return {f["key"]: f for s in menu["sections"] for f in s["fields"]}


def test_endpoints_require_auth(client):
    for method, path in (("get", "/options/menu"), ("post", "/jobs/plan"), ("get", "/presets")):
        assert getattr(client, method)(f"/api/v1{path}").status_code == 401


# --- GET /options/menu --------------------------------------------------------------------------
def test_generic_menu_without_a_dataset(client, user):
    r = client.get("/api/v1/options/menu", headers=user)
    assert r.status_code == 200
    m = r.json()
    assert m["task_type_detected"] is None and m["columns"] == []
    assert m["presets"] == ["quick", "balanced", "thorough"]
    assert "preprocessing.scaling" in fields(m)


def test_menu_for_telco_matches_the_documented_shape(client, user, telco):
    r = client.get(
        "/api/v1/options/menu", params={"dataset_id": telco, "target": "Churn"}, headers=user
    )
    assert r.status_code == 200, r.text
    m = r.json()
    assert m["task_type_detected"] == "binary"
    cols = {c["name"]: c for c in m["columns"]}
    assert cols["Contract"]["detected_type"] == "categorical" and cols["Contract"]["n_unique"] == 3
    assert cols["TotalCharges"]["detected_type"] == "numeric" and "skew" in cols["TotalCharges"]
    f = fields(m)
    imp = f["preprocessing.numeric_imputation"]
    assert (
        imp["label"] == "Fill missing numbers with"
        and imp["default"] == "auto"
        and imp["recommended"] == "auto"
    )
    auto = imp["choices"][0]
    assert auto["value"] == "auto" and auto["help"].startswith("Median if skewed")
    transform = next(
        c for c in f["preprocessing.target_transform"]["choices"] if c["value"] == "log1p"
    )
    assert transform["disabled"] and transform["disabled_reason"] == "Only for regression"
    assert f["evaluation.metric"]["default"] == "roc_auc"
    assert f["algorithms"]["default"] == [
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lightgbm",
    ]
    assert "ridge" not in {c["value"] for c in f["algorithms"]["choices"]}


def test_menu_lists_my_saved_presets_only(client, user):
    mine = client.post("/api/v1/presets", headers=user, json={"name": "mine", "config": {}}).json()
    other = _login(client)
    assert client.get("/api/v1/options/menu", headers=other).json()["saved_presets"] == []
    assert client.get("/api/v1/options/menu", headers=user).json()["saved_presets"] == [
        {"id": mine["id"], "name": "mine"}
    ]


def test_menu_errors(client, user, telco):
    other = _login(client)
    assert (
        client.get("/api/v1/options/menu", params={"dataset_id": telco}, headers=other).status_code
        == 404
    )
    bad = client.get(
        "/api/v1/options/menu", params={"dataset_id": telco, "target": "ghost"}, headers=user
    )
    assert bad.status_code == 422


# --- POST /jobs/plan --------------------------------------------------------------------------------
WALKTHROUGH = {
    "column_overrides": {
        "TotalCharges": {"type": "numeric", "imputation": "median"},
        "SeniorCitizen": {"type": "categorical", "encoding": "onehot"},
    },
}


def test_plan_for_telco_with_the_walkthrough_overrides(client, user, telco):
    body = {"dataset_id": telco, "target": "Churn", **WALKTHROUGH}
    r = client.post("/api/v1/jobs/plan", json=body, headers=user)
    assert r.status_code == 200, r.text
    plan = r.json()
    assert plan["task_type"] == "binary" and plan["errors"] == []
    cols = {c["name"]: c for c in plan["columns"]}
    assert cols["customerID"]["final_type"] == "dropped"
    assert cols["customerID"]["steps"][0] == {
        "action": "drop_column", "decided_by": "auto",
        "reason": cols["customerID"]["steps"][0]["reason"],
    }  # fmt: skip
    assert "unique" in cols["customerID"]["steps"][0]["reason"].lower()
    total = cols["TotalCharges"]
    assert total["final_type"] == "numeric"
    first = total["steps"][0]
    assert first["action"] == "set_type" and first["decided_by"] == "user"
    impute = next(s for s in total["steps"] if s["action"] == "impute")
    assert impute["decided_by"] == "user" and "median" in impute["reason"].lower()
    assert cols["SeniorCitizen"]["final_type"] == "categorical"
    assert set(plan["pipelines"]) == {"logistic_regression", "random_forest", "xgboost", "lightgbm"}
    assert plan["pipelines"]["logistic_regression"][-1] == "logistic_regression"
    assert "scaling=standard" in plan["pipelines"]["logistic_regression"]
    assert "scaling=none" in plan["pipelines"]["lightgbm"]


def test_plan_returns_rule_ids_for_every_error(client, user, telco):
    body = {
        "dataset_id": telco, "target": "Churn", "algorithms": ["ridge", "ghost", "random_forest"],
        "evaluation": {"metric": "rmse"}, "preprocessing": {"target_transform": "log1p"},
    }  # fmt: skip
    r = client.post("/api/v1/jobs/plan", json=body, headers=user)
    assert r.status_code == 422
    rules = sorted(e["rule"] for e in r.json()["errors"])
    assert rules == ["V-04", "V-04", "V-05", "V-07"]
    assert (
        client.post(
            "/api/v1/jobs/plan", json={"dataset_id": telco, "target": "nope"}, headers=user
        ).json()["errors"][0]["rule"]
        == "V-01"
    )


def test_plan_validates_ranges_and_rejects_unknown_fields(client, user, telco):
    base = {"dataset_id": telco, "target": "Churn"}
    bad = client.post(
        "/api/v1/jobs/plan", json={**base, "tuning": {"budget_minutes": 99}}, headers=user
    )
    assert bad.status_code == 422 and "tuning.budget_minutes" in bad.json()["errors"][0]["field"]
    assert (
        client.post("/api/v1/jobs/plan", json={**base, "mystery": 1}, headers=user).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/jobs/plan", json={**base, "output": {"report_formats": []}}, headers=user
        ).status_code
        == 422
    )


def test_plan_does_not_leak_other_users_datasets(client, telco):
    other = _login(client)
    r = client.post(
        "/api/v1/jobs/plan", json={"dataset_id": telco, "target": "Churn"}, headers=other
    )
    assert r.status_code == 404


def test_plan_is_rate_limited(client, user):
    from automl_forge.api.ratelimit import limiter

    limiter.enabled = True  # the fixture turns it off
    limiter.reset()
    body = {"dataset_id": str(uuid.uuid4()), "target": "x"}  # 404 still counts as a request
    codes = [
        client.post("/api/v1/jobs/plan", json=body, headers=user).status_code for _ in range(32)
    ]
    assert codes[:30] == [404] * 30 and codes[30:] == [429, 429]
    limiter.reset()
    limiter.enabled = False


def test_plan_warnings_are_returned_with_a_200(client, user, telco):
    body = {"dataset_id": telco, "target": "Churn", "preprocessing": {"pca": {"enabled": True}}}
    plan = client.post("/api/v1/jobs/plan", json=body, headers=user).json()
    assert [w["code"] for w in plan["warnings"]] == ["W-02"]


# --- /presets --------------------------------------------------------------------------------------------------
def test_preset_crud(client, user):
    cfg = {"preset": "quick", "tuning": {"budget_minutes": 3}, "algorithms": ["random_forest"]}
    r = client.post("/api/v1/presets", headers=user, json={"name": "My churn setup", "config": cfg})
    assert r.status_code == 201, r.text
    pid = r.json()["id"]
    assert r.json()["config"] == cfg
    assert client.get(f"/api/v1/presets/{pid}", headers=user).json()["name"] == "My churn setup"
    listing = client.get("/api/v1/presets", headers=user).json()
    assert listing["total"] == 1 and listing["items"][0]["id"] == pid
    assert set(listing["builtin"]) == {"quick", "balanced", "thorough"}
    up = client.put(f"/api/v1/presets/{pid}", headers=user, json={"name": "Renamed", "config": {}})
    assert up.status_code == 200 and up.json()["name"] == "Renamed" and up.json()["config"] == {}
    assert client.delete(f"/api/v1/presets/{pid}", headers=user).status_code == 204
    assert client.get(f"/api/v1/presets/{pid}", headers=user).status_code == 404
    assert client.delete(f"/api/v1/presets/{pid}", headers=user).status_code == 404


def test_preset_validation_and_unique_names(client, user):
    def create(name="p", config=None):
        return client.post(
            "/api/v1/presets", headers=user, json={"name": name, "config": config or {}}
        )

    assert create().status_code == 201
    assert create().status_code == 409
    for bad in ({"target": "Churn"}, {"dataset_id": str(uuid.uuid4())}, {"name": "x"}):
        assert create("b", bad).status_code == 422
    invalid = create("c", {"tuning": {"budget_minutes": 500}})
    assert (
        invalid.status_code == 422
        and invalid.json()["errors"][0]["field"] == "tuning.budget_minutes"
    )
    assert create("d", {"surprise": 1}).status_code == 422
    assert (
        client.post("/api/v1/presets", headers=user, json={"name": "", "config": {}}).status_code
        == 422
    )
    second = create("two").json()["id"]
    clash = client.put(f"/api/v1/presets/{second}", headers=user, json={"name": "p", "config": {}})
    assert clash.status_code == 409


def test_other_users_cannot_see_change_or_delete_my_preset(client, user):
    pid = client.post("/api/v1/presets", headers=user, json={"name": "mine", "config": {}}).json()[
        "id"
    ]
    other = _login(client)
    assert client.get(f"/api/v1/presets/{pid}", headers=other).status_code == 404
    assert (
        client.put(
            f"/api/v1/presets/{pid}", headers=other, json={"name": "x", "config": {}}
        ).status_code
        == 404
    )
    assert client.delete(f"/api/v1/presets/{pid}", headers=other).status_code == 404
    assert client.get("/api/v1/presets", headers=other).json()["total"] == 0
    assert client.get(f"/api/v1/presets/{pid}", headers=user).json()["name"] == "mine"
    # the same name is free for another user
    assert (
        client.post(
            "/api/v1/presets", headers=other, json={"name": "mine", "config": {}}
        ).status_code
        == 201
    )
