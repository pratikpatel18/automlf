"""Golden floors (TESTING.md §5.15). Slow: each dataset tunes for 5 minutes.

pytest -m slow tests/golden            (needs the Prefect server on 127.0.0.1:4200)
"""

import httpx
import pytest
from scripts.benchmark import FLOORS, ROOT, Floor, run_one


@pytest.mark.slow
@pytest.mark.parametrize("floor", FLOORS, ids=[f.name for f in FLOORS])
def test_balanced_preset_meets_the_floor(floor: Floor, tmp_path):
    try:
        httpx.get("http://127.0.0.1:4200/api/health", timeout=3).raise_for_status()
    except httpx.HTTPError:
        pytest.skip("Prefect server not reachable on 127.0.0.1:4200")
    r = run_one(floor, budget=5, out_root=tmp_path)
    assert r["status"] == "pass", r


def test_the_floor_table_matches_the_testing_doc():
    doc = (ROOT / "docs" / "TESTING.md").read_text(encoding="utf-8")
    for f in FLOORS:
        assert f"{f.bound:,.0f}" in doc if f.bound > 100 else f"{f.bound}" in doc, f.name
    assert len(FLOORS) == 5
