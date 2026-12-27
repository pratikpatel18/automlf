"""The pages end to end with Streamlit's AppTest and a fake API (TESTING.md §5.13)."""

import pytest
from streamlit.testing.v1 import AppTest
from tests.unit.ui.conftest import DS, html

from automl_forge.ui.api_client import ApiError

UI = "src/automl_forge/ui"
TARGET = f"nj_target:{DS}"
P = "nj0:balanced:binary:"  # widget key prefix of the wizard for a binary target, preset balanced


def page(name, fake=None, **state):
    at = AppTest.from_file(f"{UI}/{name}", default_timeout=30)
    if fake is not None:
        at.session_state["client"] = fake
    for k, v in state.items():
        at.session_state[k] = v
    return at.run()


def button(at, label):
    return next(b for b in at.button if b.label == label)


def wizard(fake, target="churn"):
    at = page("pages/2_New_Job.py", fake)
    at.selectbox(key=TARGET).select(target).run()
    assert not at.exception, at.exception
    return at


# --- Home -----------------------------------------------------------------------------------------
def test_pages_ask_for_login_when_there_is_no_session():
    for name in ("pages/1_Datasets.py", "pages/2_New_Job.py"):
        at = AppTest.from_file(f"{UI}/{name}", default_timeout=30).run()
        assert not at.exception and "sign in" in at.warning[0].value.lower()


def test_login_success_and_failure(fake):
    def login(email, password):
        if password != "right-password":
            raise ApiError(401, "Invalid email or password")
        fake.logged_in = True

    fake.logged_in, fake.login = False, login
    at = page("Home.py", fake)
    at.text_input(key="login_email").input("a@b.co")
    at.text_input(key="login_password").input("wrong")
    button(at, "Sign in").click().run()
    assert at.error[0].value == "Invalid email or password" and not fake.logged_in
    at.text_input(key="login_password").input("right-password")
    button(at, "Sign in").click().run()
    assert not at.exception and at.title[0].value == "Welcome back"
    assert "me@example.com" in html(at) and "Churn model" in html(at)  # who, and the latest jobs


def test_home_without_data_shows_the_first_steps(fake):
    fake.list_datasets = lambda limit=100: []
    at = page("Home.py", fake)
    assert not at.exception and "Add a table" in at.markdown[-1].value
    assert button(at, "Add a table")


# --- Datasets -------------------------------------------------------------------------------------
def test_datasets_page_shows_preview_schema_and_the_explore_chart(fake):
    at = page("pages/1_Datasets.py", fake)
    assert not at.exception, at.exception
    assert len(at.dataframe) >= 3  # preview, schema, column table
    assert len(at.get("plotly_chart")) == 1  # the histogram/levels chart for the first column
    assert at.selectbox[-1].label == "Look at a column"


def test_deleting_a_dataset_asks_first(fake):
    at = page("pages/1_Datasets.py", fake)
    at.button(key="quiet:delete").click().run()
    assert ("delete_dataset", DS) not in fake.calls
    at.button(key="danger").click().run()
    assert ("delete_dataset", DS) in fake.calls and not at.exception


# --- New Job: the wizard --------------------------------------------------------------------------
def test_the_wizard_waits_for_a_target_and_loads_nothing_before_it(fake):
    at = page("pages/2_New_Job.py", fake)
    assert not at.exception, at.exception
    assert not any(c[0] == "menu" for c in fake.calls)
    assert any("Choose a dataset and a target" in i.value for i in at.info)
    assert len(at.tabs) == 9


def test_choosing_a_target_renders_the_menu_from_the_server_schema(fake):
    at = wizard(fake)
    menu = fake.menu()
    for f in (
        menu["sections"][1]["fields"] + menu["sections"][2]["fields"]
    ):  # cleaning, preprocessing
        assert any(w.key == P + f["key"] for w in [*at.selectbox, *at.checkbox, *at.number_input, *at.text_input, *at.multiselect]), f["key"]  # fmt: skip
    assert at.info[0].value == (  # readable, not a raw dict
        "The model will predict one of two answers: **No** (50% of rows) or **Yes** (50% of rows)."
    )
    assert at.radio(key="nj_preset").value == "balanced"
    assert at.checkbox(key=P + "auto_algos").value is True  # preset picks algorithms
    assert not any(m.key == P + "algorithms" for m in at.multiselect)


def test_run_is_locked_until_the_plan_is_checked_and_again_after_any_change(fake):
    at = wizard(fake)
    assert button(at, "Run").disabled
    button(at, "Check the plan").click().run()
    assert not at.exception, at.exception
    assert [c for c in fake.calls if c[0] == "plan"][0][1]["target"] == "churn"
    assert not button(at, "Run").disabled
    at.selectbox(key=P + "tuning.mode").select("defaults_only").run()
    assert button(at, "Run").disabled
    assert any("Check the plan again" in i.value for i in at.info)


def test_run_sends_only_what_the_user_changed(fake):
    at = wizard(fake)
    at.selectbox(key=P + "tuning.mode").select("defaults_only").run()
    at.text_input(key="nj_name").input("my churn job").run()
    button(at, "Check the plan").click().run()
    button(at, "Run").click().run()
    sent = [c for c in fake.calls if c[0] == "create"][0][1]
    assert sent == {"dataset_id": DS, "target": "churn", "preset": "balanced",
                    "name": "my churn job", "tuning": {"mode": "defaults_only"}}  # fmt: skip
    assert at.session_state["job_id"] == "job-1" and "nj_plan" not in at.session_state
    assert "Job Progress" in at.info[-1].value and not at.exception  # opens there in the real app


def test_the_plan_and_the_option_rows_mark_what_the_user_decided(fake):
    at = wizard(fake)
    assert 'class="you"' not in html(at)
    at.selectbox(key=P + "tuning.mode").select("defaults_only").run()
    assert html(at).count('class="you"') == 1  # the pen mark beside the changed option
    changes = next(m.value for m in at.markdown if "with your changes" in m.value)
    assert "- Model settings: **Standard settings, no tuning**" in changes
    button(at, "Check the plan").click().run()
    assert "Scale numbers" in html(at) and "needs scaling" in html(at)  # what, and why
    assert "Auto decided all 1 columns." in html(at)


def test_picking_a_preset_changes_the_starting_values_and_is_not_overridden(fake):
    at = wizard(fake)
    at.radio(key="nj_preset").set_value("quick").run()
    key = "nj0:quick:binary:tuning.mode"
    assert at.selectbox(key=key).value == "defaults_only"  # the quick preset's choice
    button(at, "Check the plan").click().run()
    button(at, "Run").click().run()
    sent = [c for c in fake.calls if c[0] == "create"][0][1]
    assert sent == {"dataset_id": DS, "target": "churn", "preset": "quick"}  # nothing repeated


def test_choosing_algorithms_by_hand_sends_them(fake):
    at = wizard(fake)
    at.checkbox(key=P + "auto_algos").uncheck().run()
    at.multiselect(key=P + "algorithms").set_value(["logistic_regression"]).run()
    button(at, "Check the plan").click().run()
    button(at, "Run").click().run()
    assert [c for c in fake.calls if c[0] == "create"][0][1]["algorithms"] == [
        "logistic_regression"
    ]


def test_plan_errors_are_listed_with_rule_ids_and_block_run(fake):
    fake.plan_error = ApiError(422, "The configuration has errors", [{"rule": "V-03", "message": "too many classes"}])  # fmt: skip
    at = wizard(fake)
    button(at, "Check the plan").click().run()
    assert any("V-03" in e.value and "too many classes" in e.value for e in at.error)
    assert button(at, "Run").disabled


def test_a_quota_error_on_run_is_shown_and_no_job_is_claimed(fake):
    at = wizard(fake)
    button(at, "Check the plan").click().run()
    fake.create_job = lambda cfg: (_ for _ in ()).throw(
        ApiError(422, "Too many active jobs", [{"rule": "V-16", "message": "limit 2"}])
    )
    button(at, "Run").click().run()
    assert any("V-16" in m.value for m in at.markdown) and "job_id" not in at.session_state


def test_saving_a_preset_stores_the_choices_without_dataset_target_or_name(fake):
    at = wizard(fake)
    at.selectbox(key=P + "tuning.mode").select("defaults_only").run()
    at.text_input(key="nj_name").input("a job").run()
    at.text_input(key="nj_pname").input("Fast setup").run()
    button(at, "Save preset").click().run()
    name, cfg = next(c[1:] for c in fake.calls if c[0] == "save_preset")
    assert name == "Fast setup" and cfg == {
        "preset": "balanced",
        "tuning": {"mode": "defaults_only"},
    }


def test_loading_a_saved_preset_applies_its_values(fake):
    at = wizard(fake)
    button(at, "Load it").click().run()
    assert at.radio(key="nj_preset").value == "quick"
    assert at.selectbox(key="nj1:quick:binary:tuning.mode").value == "optuna"  # saved value wins


@pytest.mark.parametrize("target", ["tenure", "plan"])
def test_other_targets_render_without_errors(fake, target):
    assert not wizard(fake, target).exception
