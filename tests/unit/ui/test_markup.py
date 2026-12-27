"""Column names, file names and reasons come from users: the shared HTML must escape them."""

import pytest

from automl_forge.ui.components import job_list, markup, plan_view

EVIL = "<img src=x onerror=alert(1)>\"'&"


@pytest.mark.parametrize(
    "made",
    [
        markup.table([EVIL], [[EVIL, EVIL]], numbers=(1,)),
        markup.sheet(EVIL, EVIL, markup.head(EVIL), [], foot=EVIL),
        markup.status(EVIL),
        plan_view.group_html(
            EVIL, EVIL, [{"action": EVIL, "decided_by": "auto", "reason": EVIL}]
        ),
        plan_view.log_rows(
            [{"stage": EVIL, "action": EVIL, "column": EVIL, "decided_by": "auto", "reason": EVIL,
              "params": {"algorithm": EVIL}}],
            str,
        ),
    ],
)  # fmt: skip
def test_nothing_a_user_wrote_becomes_markup(made):
    assert "&lt;img" in made and "<img" not in made


def test_a_job_row_escapes_its_names(fake, monkeypatch):
    monkeypatch.setattr(job_list, "nice", str)  # the readable names come from the API
    job = {**fake.jobs[0], "name": EVIL, "target": EVIL, "preset": EVIL, "metric": EVIL}
    row = job_list.row_html(job, EVIL)
    assert "<img" not in row and row.count("&lt;img") == 5


def test_a_table_names_its_rows_and_columns():
    made = markup.table(["Model", "Test"], [["XGBoost", 0.85]], numbers=(1,))
    assert "<thead><tr><th>Model</th>" in made and '<th scope="row">XGBoost</th>' in made
    assert '<td class="n">0.85</td>' in made
