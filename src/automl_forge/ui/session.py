"""Streamlit glue shared by every page: the API client lives in the browser session."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import streamlit as st
from streamlit.errors import StreamlitAPIException

from automl_forge.ui.api_client import ApiClient, ApiError


def client() -> ApiClient:
    if "client" not in st.session_state:
        st.session_state["client"] = ApiClient()
    return st.session_state["client"]  # type: ignore[no-any-return]


def show_error(exc: ApiError, signing_in: bool = False) -> None:
    """A rule list when the API sent one, otherwise the plain message. Outside the sign-in form a
    401 means the session ended; on it, 401 just means wrong credentials."""
    if exc.status == 401 and not signing_in:
        st.error("Your session has ended. Please sign in again on the Home page.")
        return
    st.error(exc.detail)
    for e in exc.errors:
        st.markdown(f"- **{e.get('rule') or e.get('field') or 'error'}**: {e.get('message')}")


def guard(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Calls the API; on failure shows the error and stops this page run."""
    try:
        return fn(*args, **kwargs)
    except ApiError as exc:
        show_error(exc)
        st.stop()


def cached(key: str, fn: Callable[[], Any], missing_ok: bool = False) -> Any:
    """Per-session memo for results that never change once a job is finished. Deliberately not
    st.cache_data, which is shared across users and would skip the API's ownership check."""
    store: dict[str, Any] = st.session_state.setdefault("_memo", {})
    if key not in store:
        try:
            store[key] = fn()
        except ApiError as exc:
            if missing_ok and exc.status == 404:
                return None  # e.g. no explanation for this model: not cached, not an error
            show_error(exc)
            st.stop()
    return store[key]


def go(label: str, page: str, name: str, job_id: str | None = None, key: str | None = None) -> None:
    """A button that opens another page, optionally remembering which job to show."""
    if st.button(label, key=key):
        if job_id:
            st.session_state["job_id"] = job_id
        try:
            st.switch_page(page)
        except StreamlitAPIException:  # page not reachable (e.g. run on its own): tell the user
            st.info(f"Open **{name}** in the sidebar.")


def require_login() -> ApiClient:
    """Every page except Home starts here. Also draws the sidebar user box."""
    c = client()
    if not c.logged_in:
        st.warning("Please sign in on the Home page first.")
        st.stop()
    with st.sidebar:
        st.caption(f"Signed in as {st.session_state.get('email', 'you')}")
        if st.button("Sign out"):
            c.logout()
            st.session_state.clear()
            st.rerun()
    return c
