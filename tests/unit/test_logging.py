from automl_forge.common.logging import redact_processor


def test_redacts_sensitive_keys_recursively():
    out = redact_processor(
        None,
        "",
        {
            "event": "x",
            "password": "hunter2",
            "Authorization": "Bearer abc",
            "details": {"refresh_token": "t", "ok": 1},
            "items": [{"api_key": "k", "n": 2}],
        },
    )
    assert out["password"] == "***"
    assert out["Authorization"] == "***"
    assert out["details"] == {"refresh_token": "***", "ok": 1}
    assert out["items"] == [{"api_key": "***", "n": 2}]
    assert out["event"] == "x"
