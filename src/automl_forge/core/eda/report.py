"""eda_report.html from the EDA result. Autoescaped: column names and values are untrusted.

shortcut: plots load plotly.js from a CDN, so the report needs internet to draw charts;
bundle the script (about 3.5 MB) if offline viewing matters.
"""

import itertools
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

_env = Environment(
    loader=FileSystemLoader(Path(__file__).resolve().parent.parent / "templates"),
    autoescape=select_autoescape(default=True, default_for_string=True),
)


def render_report(eda: dict[str, Any], title: str, target: str | None = None) -> str:
    counter = itertools.count()
    template = _env.get_template("eda_report.html.j2")
    return template.render(eda=eda, title=title, target=target, loop_id=lambda: next(counter))
