import uuid

import httpx
import pytest
from botocore.exceptions import ClientError

from automl_forge.storage.s3 import S3Storage

pytestmark = pytest.mark.integration


@pytest.fixture
def s3(settings):
    return S3Storage(settings)


def test_roundtrip_exists_delete(s3):
    key = f"_test/{uuid.uuid4()}.txt"
    assert not s3.exists("datasets", key)
    s3.upload("datasets", key, b"hello", "text/plain")
    assert s3.exists("datasets", key)
    assert s3.download("datasets", key) == b"hello"
    s3.delete("datasets", key)
    assert not s3.exists("datasets", key)


def test_presigned_url_downloads(s3):
    key = f"_test/{uuid.uuid4()}.txt"
    s3.upload("exports", key, b"zip-bytes")
    try:
        r = httpx.get(s3.presign("exports", key))
        assert r.status_code == 200
        assert r.content == b"zip-bytes"
    finally:
        s3.delete("exports", key)


def test_expired_presigned_url_rejected(s3):
    key = f"_test/{uuid.uuid4()}.txt"
    s3.upload("exports", key, b"x")
    try:
        url = s3.presign("exports", key, expires=1)
        import time

        time.sleep(2)
        assert httpx.get(url).status_code == 403
    finally:
        s3.delete("exports", key)


def test_missing_bucket_raises(s3):
    with pytest.raises(ClientError):
        s3.check_bucket("no-such-bucket")


def test_app_user_cannot_create_or_read_other_buckets(s3):  # S-SEC-3
    from botocore.exceptions import ClientError

    with pytest.raises(ClientError) as e:
        s3._c.create_bucket(Bucket=f"intruder-{uuid.uuid4().hex[:8]}")
    assert e.value.response["Error"]["Code"] in ("AccessDenied", "403")
    with pytest.raises(ClientError):
        s3._c.list_objects_v2(Bucket="not-ours")
