"""Pieces of HTML the pages share: a status, who decided, a table on paper (style.css).

Column names and reasons come from a user's file, so every value goes through `esc`, which lets
only `Html` (made here) pass; `st.html` also cleans the result with DOMPurify in the browser."""

from __future__ import annotations

from collections.abc import Collection, Iterable
from html import escape
from typing import Any

STATUS = {  # API status -> (Material Symbols icon, words)
    "pending": ("schedule", "Waiting"),
    "queued": ("schedule", "Waiting"),
    "running": ("progress_activity", "Running"),
    "succeeded": ("check_circle", "Done"),
    "partial_success": ("error", "Partly done"),
    "failed": ("cancel", "Failed"),
    "cancelled": ("block", "Cancelled"),
    "skipped": ("do_not_disturb_on", "Skipped"),
    "active": ("check_circle", "Live"),
    "paused": ("pause_circle", "Paused"),
}

KIND = {  # detected column type -> words
    "numeric": "Number",
    "categorical": "Category",
    "boolean": "Yes or no",
    "datetime": "Date",
    "text": "Text",
    "id_like": "ID",
    "constant": "One value",
    "dropped": "Left out",
}


class Html(str):
    """Markup that is safe as it is."""


def esc(value: Any) -> str:
    return value if isinstance(value, Html) else escape(str(value))


def status_words(key: str) -> str:
    return STATUS.get(key, ("", key))[1]


def status(key: str) -> Html:
    icon = STATUS.get(key, ("", key))[0]
    return Html(
        f'<span class="status {esc(key)}"><i aria-hidden="true">{icon}</i>'
        f"{esc(status_words(key))}</span>"
    )


def who(by: str) -> str:
    """The pen mark is only for the person's own decisions."""
    return Html('<span class="you">You</span>') if by == "user" else by.capitalize()


def head(*titles: str, numbers: Collection[int] = ()) -> str:
    cells = (f"<th{_n(i in numbers)}>{esc(t)}</th>" for i, t in enumerate(titles))
    return f"<thead><tr>{''.join(cells)}</tr></thead>"


def _n(number: bool) -> str:
    return ' class="n"' if number else ""


def table(
    titles: list[str],
    rows: Iterable[Iterable[Any]],
    numbers: Collection[int] = (),
    kind: str = "",
) -> str:
    """A plain table; the first cell names its row. `numbers`: columns to align right."""
    body = "".join(
        f'<tr><th scope="row">{esc(first)}</th>'
        + "".join(f"<td{_n(i in numbers)}>{esc(cell)}</td>" for i, cell in enumerate(rest, 1))
        + "</tr>"
        for first, *rest in rows
    )
    return (
        f'<div class="scroll-x"><table class="figures {kind}">{head(*titles, numbers=numbers)}'
        f"<tbody>{body}</tbody></table></div>"
    )


def sheet(
    title: str, note: str, head_html: str, bodies: Iterable[str], foot: str = "", kind: str = ""
) -> str:
    """A bordered sheet around one table. `title`, `note` and `foot` are plain text."""
    end = f"<footer><p>{esc(foot)}</p></footer>" if foot else ""
    return (
        f'<div class="sheet {kind}"><header><b>{esc(title)}</b><p>{esc(note)}</p></header>'
        f'<div class="scroll" tabindex="0" role="region" aria-label="{esc(title)}">'
        f"<table>{head_html}{''.join(bodies)}</table></div>{end}</div>"
    )
