"""Streamlit glue shared by every page: the look, the API client in the browser session, and the
steps pages repeat (open another page, ask before deleting, show an error)."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import streamlit as st
from streamlit.errors import StreamlitAPIException

from automl_forge.ui.api_client import ApiClient, ApiError
from automl_forge.ui.components.markup import esc

CSS = (Path(__file__).parent / "style.css").read_text(encoding="utf-8")
ICON = (  # the three sheets of the landing page: plan, log, download
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32' stroke='#1C2430' stroke-width='2'>"
    "<path fill='#F9D2DB' d='M9 9h20v20H9z'/><path fill='#FBEC94' d='M6 6h20v20H6z'/>"
    "<path fill='#fff' d='M3 3h20v20H3z'/></svg>"
)


def style(css: str) -> None:
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def page(title: str | None = None) -> None:
    """First call of every page: tab title, wide layout, the shared style, and the message the
    last click left behind (see `confirm`)."""
    st.set_page_config(
        page_title=f"{title} - AutoML Forge" if title else "AutoML Forge",
        page_icon=ICON,
        layout="wide",
    )
    here = (title or "Home").replace(" ", "_")
    style(
        f"{CSS} [data-testid='stSidebarNavLink'][href$='/{here}']"
        " { --here: var(--pen); --here-paper: var(--paper); --here-hover: none; }"
    )
    message = st.session_state.pop("flash", None)
    if isinstance(message, ApiError):
        show_error(message)
    elif message:
        st.toast(message, icon=":material/check:")


def client() -> ApiClient:
    if "client" not in st.session_state:
        # A proxy in front (Caddy) adds the real address last. Without one the visitor writes this
        # header, and could dodge the sign-in limit with a new address every time.
        behind_proxy = os.environ.get("BEHIND_PROXY")
        seen = st.context.headers.get("X-Forwarded-For", "") if behind_proxy else ""
        st.session_state["client"] = ApiClient(visitor=seen.split(",")[-1].strip())
    return st.session_state["client"]  # type: ignore[no-any-return]


def names() -> dict[str, str]:
    """Readable algorithm and metric names (`Logistic Regression`, `ROC AUC`), fetched once."""
    if "_names" not in st.session_state:
        try:
            st.session_state["_names"] = client().names()
        except ApiError:
            return {}  # the keys are still correct, only less readable
    return st.session_state["_names"]  # type: ignore[no-any-return]


def nice(key: str) -> str:
    return names().get(key, key)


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


def open_page(page: str, name: str, job_id: str | None = None) -> None:
    """Goes to another page, optionally remembering which job to show there."""
    if job_id:
        st.session_state["job_id"] = job_id
    try:
        st.switch_page(page)
    except StreamlitAPIException:  # page not reachable (e.g. run on its own): tell the user
        st.info(f"Open **{name}** in the menu.")


def go(label: str, page: str, name: str, job_id: str | None = None, **button: Any) -> None:
    """A button that opens another page."""
    if st.button(label, **button):
        open_page(page, name, job_id)


def confirm(title: str, text: str, yes: str, no: str, action: Callable[[], Any], done: str) -> None:
    """A dialog before something is lost for good. The call is a button callback: the next page
    run then shows the new state, and `page` shows `done` or the API's error."""

    def run() -> None:
        try:
            action()
            st.session_state["flash"] = done
        except ApiError as exc:
            st.session_state["flash"] = exc

    def ask() -> None:
        st.write(text)
        a, b = st.columns(2)  # the safe choice comes first, so it has the keyboard focus
        stay = a.button(no, use_container_width=True)
        sure = b.button(yes, key="danger", type="primary", on_click=run, use_container_width=True)
        if stay or sure:
            st.rerun()

    st.dialog(title)(ask)()


def require_login() -> ApiClient:
    """Every page except Home starts here. Also draws the user box in the menu."""
    c = client()
    if not c.logged_in:
        st.warning("Please sign in first.")
        go("Go to sign in", "Home.py", "Home")
        st.stop()
    if "me" not in st.session_state:
        st.session_state["me"] = guard(c.me)
    me = st.session_state["me"]
    if me["role"] != "admin":  # the API enforces the role; this only keeps the menu honest
        style("[data-testid='stSidebarNavItems'] li:has([href$='/Admin']) { display: none; }")
    with st.sidebar:
        st.html(f"<p class='soft'>Signed in as<br>{esc(me['email'])}</p>")
        if st.button("Sign out"):
            c.logout()
            st.session_state.clear()
            st.rerun()
    return c
