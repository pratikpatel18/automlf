"""Sign in or create an account. Once signed in: the next step and the latest jobs."""

import streamlit as st

from automl_forge.ui.api_client import ApiClient, ApiError
from automl_forge.ui.components import job_list, markup
from automl_forge.ui.session import client, go, guard, page, require_login, show_error, style

EXAMPLE = [  # column, plan, decided by: three lines of the plan for sample_data/telco_churn.csv
    ("customerID", "Drop it", "auto"),
    ("gender", "Leave it out", "user"),
    ("TotalCharges", "Fill blanks with the mean", "auto"),
]


def sign_in(c: ApiClient) -> None:
    style(  # the other pages need a session, so there is no menu yet
        "[data-testid='stSidebar'], [data-testid='stSidebarCollapsedControl'] { display: none; }"
    )
    st.html('<p class="brand">AutoML Forge</p>')
    about, form = st.columns([7, 5], gap="large")
    with about, st.container(key="welcome"):
        st.title("See the plan before it trains")
        st.markdown(
            "Upload a table and pick the column to predict. You see what will happen to every "
            "column, and why. Change what you disagree with, run it, and download a tested model."
        )
        rows = (
            f'<tr><th scope="row">{a}</th><td>{b}</td><td>{markup.who(by)}</td></tr>'
            for a, b, by in EXAMPLE
        )
        st.html(
            '<div class="stack" role="img" aria-label="An example plan: Auto decides two columns, '
            'you decide one">'
            + markup.sheet("Plan for telco_churn.csv", "Predict: Churn",
                           markup.head("Column", "What will happen", "Decided by"),
                           (f"<tbody>{r}</tbody>" for r in rows), kind="small")
            + "</div>"
        )  # fmt: skip
    with form:
        old, new = st.tabs(["Sign in", "Create account"])
    with old, st.form("login", border=False):
        email = st.text_input("Email", key="login_email", autocomplete="email")
        password = st.text_input(
            "Password", type="password", key="login_password", autocomplete="current-password"
        )
        if st.form_submit_button("Sign in", type="primary", use_container_width=True):
            try:
                c.login(email, password)
                st.rerun()
            except ApiError as exc:
                show_error(exc, signing_in=True)
    with new, st.form("register", border=False):
        r_email = st.text_input("Email", key="reg_email", autocomplete="email")
        r_name = st.text_input("Name (optional)", key="reg_name", autocomplete="name")
        r_pass = st.text_input(
            "Password (at least 10 characters)", type="password", key="reg_password",
            autocomplete="new-password",
        )  # fmt: skip
        if st.form_submit_button("Create account", type="primary", use_container_width=True):
            try:
                c.register(r_email, r_pass, r_name)
                c.login(r_email, r_pass)
                st.rerun()
            except ApiError as exc:
                show_error(exc, signing_in=True)


page()
if not client().logged_in:
    sign_in(client())
    st.stop()

c = require_login()
datasets = guard(c.list_datasets)
jobs = guard(c.list_jobs, limit=5)
if not datasets:
    st.title("Welcome")
    with st.container(key="paper"):
        st.markdown(
            "1. **Add a table.** CSV, Excel or Parquet. To try it out, use `telco_churn.csv` from "
            "the project's `sample_data` folder.\n"
            "2. **Pick the column to predict** and check the plan. Everything starts on Auto.\n"
            "3. **Run it.** You get ranked models, the reasons, and a ZIP to keep."
        )
        go("Add a table", "pages/1_Datasets.py", "Datasets", type="primary")
    st.stop()

with st.container(key="bar"):
    st.title("Welcome back")
    go("New job", "pages/2_New_Job.py", "New Job", type="primary")
    go("Add a table", "pages/1_Datasets.py", "Datasets")
with st.container(key="paper"):
    st.header("Latest jobs")
    if jobs:
        job_list.render(c, jobs, {d["id"]: d["name"] for d in datasets})
    else:
        st.markdown("Nothing has run yet. Start with **New job**.")
