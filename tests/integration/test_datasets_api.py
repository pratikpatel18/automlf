import io
import uuid

import pandas as pd
import pyarrow.parquet as pq
import pytest
from sqlalchemy import select, text
from tests import malicious as m

from automl_forge.common.config import get_settings
from automl_forge.db.models import AuditEvent, Dataset
from automl_forge.storage.s3 import S3Storage

pytestmark = pytest.mark.integration
PASSWORD = "a-long-enough-pass"
CSV = b"id,age,city\n1,30,Paris\n2,,Rome\n3,41,Oslo\n"


@pytest.fixture
def user(client):
    email = f"{uuid.uuid4().hex[:10]}@example.com"
    client.post("/api/v1/auth/register", json={"email": email, "password": PASSWORD})
    tokens = client.post("/api/v1/auth/login", json={"email": email, "password": PASSWORD}).json()
    return {"Authorization": f"Bearer {tokens['access_token']}"}


@pytest.fixture(autouse=True)
def _remove_stored_objects(db, settings):
    yield
    s3 = S3Storage(settings)
    for ds in db.scalars(select(Dataset)):
        for key in (ds.raw_key, ds.parquet_key):
            s3.delete("datasets", key)


def _upload(client, headers, content=CSV, filename="data.csv", **form):
    return client.post(
        "/api/v1/datasets", headers=headers, files={"file": (filename, content)}, data=form
    )


def _env(monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    get_settings.cache_clear()
    return lambda: get_settings.cache_clear()


def test_requires_auth(client):
    assert client.post("/api/v1/datasets", files={"file": ("a.csv", CSV)}).status_code == 401
    assert client.get("/api/v1/datasets").status_code == 401


def test_upload_csv_end_to_end(client, user, db, settings):
    r = _upload(client, user, name="My data")
    assert r.status_code == 201, r.text
    body = r.json()
    assert (body["name"], body["file_format"], body["n_rows"], body["n_cols"]) == (
        "My data",
        "csv",
        3,
        3,
    )
    assert body["status"] == "ready"
    assert body["duplicate_of"] is None
    assert {c["name"]: c["n_missing"] for c in body["schema"]} == {"id": 0, "age": 1, "city": 0}

    ds = db.get(Dataset, uuid.UUID(body["id"]))
    assert ds.raw_key.endswith("/raw.csv") and ds.parquet_key.endswith("/data.parquet")
    s3 = S3Storage(settings)
    assert s3.download("datasets", ds.raw_key) == CSV  # untouched original
    assert pq.read_table(io.BytesIO(s3.download("datasets", ds.parquet_key))).num_rows == 3
    event = db.scalar(select(AuditEvent).where(AuditEvent.event == "dataset_upload"))
    assert event.details["dataset_id"] == body["id"]


def test_detail_has_profile_summary(client, user):
    ds = _upload(client, user).json()
    detail = client.get(f"/api/v1/datasets/{ds['id']}", headers=user).json()
    cols = {c["name"]: c for c in detail["profile_summary"]["columns"]}
    assert cols["age"]["missing_pct"] == pytest.approx(1 / 3, abs=1e-4)
    assert detail["original_filename"] == "data.csv"


def test_upload_xlsx_and_parquet(client, user, tmp_path):
    xlsx = m.good_xlsx(tmp_path / "a.xlsx")
    r = _upload(client, user, xlsx.read_bytes(), "a.xlsx")
    assert (r.status_code, r.json()["file_format"], r.json()["n_rows"]) == (201, "xlsx", 3)
    buf = io.BytesIO()
    pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_parquet(buf)
    r = _upload(client, user, buf.getvalue(), "a.parquet")
    assert (r.status_code, r.json()["file_format"], r.json()["n_cols"]) == (201, "parquet", 2)


def test_latin1_semicolon_file_parses_correctly(client, user):  # AC B2
    r = _upload(client, user, "nom;ville\nRené;Genève\n".encode("latin-1"), "fr.csv")
    assert r.status_code == 201
    preview = client.get(f"/api/v1/datasets/{r.json()['id']}/preview", headers=user).json()
    assert preview == {"columns": ["nom", "ville"], "rows": [["René", "Genève"]]}


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("evil.exe", b"MZ\x90\x00" + b"\x00" * 100),
        ("model.pkl", b"\x80\x04\x95 pickle"),
        ("model.joblib", b"x"),
        ("renamed.csv", b"MZ\x90\x00\x03\x00" + b"\x00" * 50),
        ("fake.xlsx", CSV),
        ("fake.parquet", CSV),
        ("noext", CSV),
    ],
)
def test_unsupported_types_are_415(client, user, filename, content):
    r = _upload(client, user, content, filename)
    assert r.status_code == 415
    assert r.headers["content-type"].startswith("application/problem+json")


def test_too_many_columns_is_422(client, user, tmp_path):  # AC B3
    r = _upload(client, user, m.wide_csv(tmp_path / "w.csv", 501).read_bytes())
    assert r.status_code == 422
    assert "columns" in r.json()["detail"]


def test_too_many_rows_is_422(client, user, monkeypatch):
    reset = _env(monkeypatch, MAX_ROWS=2)
    try:
        assert _upload(client, user).status_code == 422
    finally:
        monkeypatch.undo()
        reset()


@pytest.mark.parametrize("content", [b"", b"a,b\n", b"a,b\n1,2\n1,2,3,4\n"])
def test_unusable_csv_is_422(client, user, content):
    assert _upload(client, user, content).status_code == 422


def test_body_too_large_is_413(client, user, monkeypatch):  # AC B3 (limit lowered to 1 MB)
    reset = _env(monkeypatch, MAX_UPLOAD_MB=1)
    try:
        big = b"a\n" + b"1\n" * (1_500_000)  # ~3 MB
        r = _upload(client, user, big)
        assert r.status_code == 413
        over_file_limit = 1_048_576 + 1000  # > 1 MiB file limit, < 2 MiB body cap
        just_over = b"a\n" + b"1\n" * (over_file_limit // 2)
        assert _upload(client, user, just_over).status_code == 413
    finally:
        monkeypatch.undo()
        reset()


def test_malicious_xlsx_files_are_422(client, user, tmp_path, monkeypatch):
    for build in (m.billion_laughs_xlsx, m.macro_xlsx, m.external_link_xlsx):
        r = _upload(client, user, build(tmp_path / f"{build.__name__}.xlsx").read_bytes(), "x.xlsx")
        assert r.status_code == 422, build.__name__
    from automl_forge.core import loaders

    monkeypatch.setattr(loaders, "MAX_UNPACKED_BYTES", 2 << 20)
    bomb = m.zip_bomb_xlsx(tmp_path / "bomb.xlsx", 4).read_bytes()
    assert _upload(client, user, bomb, "bomb.xlsx").status_code == 422


def test_path_traversal_filename_is_sanitized_and_keys_are_uuids(client, user, db):
    r = _upload(client, user, filename="../../etc/passwd.csv")
    assert r.status_code == 201
    ds = db.get(Dataset, uuid.UUID(r.json()["id"]))
    assert ds.original_filename == "passwd.csv"
    assert ".." not in ds.raw_key and "passwd" not in ds.raw_key


def test_formula_and_script_values_stored_as_plain_text(client, user):
    content = b'<script>alert(1)</script>,b\n"=HYPERLINK(""http://x"")",1\n'
    r = _upload(client, user, content)
    assert r.status_code == 201
    p = client.get(f"/api/v1/datasets/{r.json()['id']}/preview", headers=user).json()
    assert p["columns"][0] == "<script>alert(1)</script>"
    assert p["rows"][0][0].startswith("=HYPERLINK")  # escaped only when exporting CSV (Phase 17)


def test_duplicate_upload_is_flagged_not_blocked(client, user):
    first = _upload(client, user).json()
    second = _upload(client, user)
    assert second.status_code == 201
    assert second.json()["duplicate_of"] == first["id"]


def test_preview_limits_and_nulls(client, user):
    csv = b"a,b\n" + b"".join(b"%d,\n" % i for i in range(600))
    ds = _upload(client, user, csv).json()
    url = f"/api/v1/datasets/{ds['id']}/preview"
    default = client.get(url, headers=user).json()
    assert len(default["rows"]) == 100
    assert default["rows"][0][1] is None  # NaN -> null
    assert len(client.get(url + "?rows=500", headers=user).json()["rows"]) == 500
    assert client.get(url + "?rows=501", headers=user).status_code == 422
    assert client.get(url + "?rows=0", headers=user).status_code == 422


def test_list_is_paginated_and_per_user(client, user):
    other = {"Authorization": "Bearer " + _token(client)}
    for _ in range(3):
        _upload(client, user)
    _upload(client, other)
    page = client.get("/api/v1/datasets?limit=2", headers=user).json()
    assert (page["total"], len(page["items"]), page["limit"], page["offset"]) == (3, 2, 2, 0)
    assert client.get("/api/v1/datasets?limit=101", headers=user).status_code == 422
    assert client.get("/api/v1/datasets", headers=other).json()["total"] == 1


def _token(client):
    email = f"{uuid.uuid4().hex[:10]}@example.com"
    client.post("/api/v1/auth/register", json={"email": email, "password": PASSWORD})
    return client.post("/api/v1/auth/login", json={"email": email, "password": PASSWORD}).json()[
        "access_token"
    ]


def test_other_users_get_404_everywhere(client, user):
    ds = _upload(client, user).json()
    other = {"Authorization": "Bearer " + _token(client)}
    for method, url in [
        ("get", f"/api/v1/datasets/{ds['id']}"),
        ("get", f"/api/v1/datasets/{ds['id']}/preview"),
        ("delete", f"/api/v1/datasets/{ds['id']}"),
        ("get", f"/api/v1/datasets/{uuid.uuid4()}"),
    ]:
        assert getattr(client, method)(url, headers=other).status_code == 404, url
    assert client.get(f"/api/v1/datasets/{ds['id']}", headers=user).status_code == 200


def test_delete_is_soft_and_hides_the_dataset(client, user, db):
    ds = _upload(client, user).json()
    assert client.delete(f"/api/v1/datasets/{ds['id']}", headers=user).status_code == 204
    assert client.get(f"/api/v1/datasets/{ds['id']}", headers=user).status_code == 404
    assert client.get("/api/v1/datasets", headers=user).json()["total"] == 0
    assert client.delete(f"/api/v1/datasets/{ds['id']}", headers=user).status_code == 404
    row = db.execute(text("select status from datasets where id = :i"), {"i": ds["id"]}).scalar()
    assert row == "deleted"
    # a deleted upload no longer counts as the original of a duplicate
    assert _upload(client, user).json()["duplicate_of"] is None


def test_failed_storage_leaves_no_row_or_orphans(client, user, db, settings):
    from automl_forge.api.deps import get_storage
    from automl_forge.api.main import app

    class Flaky(S3Storage):
        stored: list[str] = []

        def upload(self, bucket, key, data, content_type=None):
            if self.stored:  # the Parquet copy fails after the raw file was stored
                raise RuntimeError("storage down")
            super().upload(bucket, key, data, content_type)
            self.stored.append(key)

    storage = Flaky(settings)
    app.dependency_overrides[get_storage] = lambda: storage
    before = db.scalar(text("select count(*) from datasets"))
    assert _upload(client, user).status_code == 500
    assert db.scalar(text("select count(*) from datasets")) == before
    assert len(storage.stored) == 1
    assert not storage.exists("datasets", storage.stored[0])  # the raw file was cleaned up


def _suggest(client, user, ds_id, target):
    return client.get(
        f"/api/v1/datasets/{ds_id}/target-suggestion", params={"target": target}, headers=user
    )


def test_target_suggestion(client, user):
    rows = ["label,score,flag,kind,const"]
    rows += [
        f"{'yes' if i % 10 == 0 else 'no'},{i * 1.37},{i % 2},{'abc'[i % 3]},k" for i in range(300)
    ]
    ds = _upload(client, user, "\n".join(rows).encode()).json()["id"]

    r = _suggest(client, user, ds, "label").json()
    assert r["task_type"] == "binary" and r["n_classes"] == 2
    assert r["class_balance"] == {"no": 0.9, "yes": 0.1}
    assert r["imbalance_ratio"] == pytest.approx(1 / 9, abs=1e-5)
    codes = {w["code"] for w in r["warnings"]}
    assert "imbalance" in codes and "constant" in codes  # const column is a column warning

    assert _suggest(client, user, ds, "score").json()["task_type"] == "regression"
    assert _suggest(client, user, ds, "score").json()["target_min"] == 0.0
    assert _suggest(client, user, ds, "kind").json()["task_type"] == "multiclass"


def test_target_suggestion_errors(client, user):
    many = "t\n" + "\n".join(f"c{i}" for i in range(60))
    ds = _upload(client, user, many.encode()).json()["id"]
    r = _suggest(client, user, ds, "t")
    assert r.status_code == 422 and "50" in r.json()["detail"]
    assert _suggest(client, user, ds, "nope").status_code == 422
    one = _upload(client, user, b"t\na\na\na\n").json()["id"]
    assert _suggest(client, user, one, "t").status_code == 422  # one class only
    assert client.get(f"/api/v1/datasets/{ds}/target-suggestion", headers=user).status_code == 422


def test_target_suggestion_is_owner_only(client, user):
    ds = _upload(client, user).json()["id"]
    email = f"{uuid.uuid4().hex[:10]}@example.com"
    client.post("/api/v1/auth/register", json={"email": email, "password": PASSWORD})
    tok = client.post("/api/v1/auth/login", json={"email": email, "password": PASSWORD}).json()
    other = {"Authorization": f"Bearer {tok['access_token']}"}
    assert _suggest(client, other, ds, "age").status_code == 404
    assert client.get(f"/api/v1/datasets/{ds}/target-suggestion?target=age").status_code == 401
