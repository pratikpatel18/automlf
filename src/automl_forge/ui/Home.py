"""Sign in / create account. The other pages need a session started here."""

import streamlit as st

from automl_forge.ui.api_client import ApiError
from automl_forge.ui.session import client, show_error

st.set_page_config(page_title="AutoML Forge", page_icon=None, layout="wide")
st.title("AutoML Forge")
st.write("Upload a table, pick what to predict, and get a trained model, a report and a ZIP.")

c = client()
if c.logged_in:
    st.success(
        f"Signed in as {st.session_state.get('email', 'you')}. Open **Datasets** in the sidebar."
    )
    if st.button("Sign out"):
        c.logout()
        st.session_state.clear()
        st.rerun()
    st.stop()

sign_in, create = st.tabs(["Sign in", "Create account"])
with sign_in, st.form("login"):
    email = st.text_input("Email", key="login_email")
    password = st.text_input("Password", type="password", key="login_password")
    if st.form_submit_button("Sign in"):
        try:
            c.login(email, password)
            st.session_state["email"] = email
            st.rerun()
        except ApiError as exc:
            show_error(exc, signing_in=True)

with create, st.form("register"):
    r_email = st.text_input("Email", key="reg_email")
    r_name = st.text_input("Name (optional)", key="reg_name")
    r_pass = st.text_input(
        "Password", type="password", key="reg_password", help="At least 10 characters"
    )
    if st.form_submit_button("Create account"):
        try:
            c.register(r_email, r_pass, r_name)
            c.login(r_email, r_pass)
            st.session_state["email"] = r_email
            st.rerun()
        except ApiError as exc:
            show_error(exc, signing_in=True)
