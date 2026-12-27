"""Upload, preview, inspect and delete datasets."""

import pandas as pd
import streamlit as st

from automl_forge.ui.components import eda_view
from automl_forge.ui.components.markup import KIND
from automl_forge.ui.session import confirm, go, guard, page, require_login

SCHEMA = {"name": "Column", "inferred_type": "Type", "dtype": "Stored as",
          "n_unique": "Unique values", "n_missing": "Missing"}  # fmt: skip

page("Datasets")
c = require_login()
st.title("Datasets")
ss = st.session_state
items = guard(c.list_datasets)

with st.expander("Add a table", expanded=not items):
    round_ = ss.setdefault("uploads", 0)  # a new key empties the form after an upload
    file = st.file_uploader(
        "CSV, Excel or Parquet file", type=["csv", "xlsx", "parquet"], key=f"file:{round_}"
    )
    name = st.text_input("Name (optional)", key=f"name:{round_}")
    if st.button("Upload", type="primary", disabled=file is None) and file is not None:
        with st.spinner("Uploading and reading every column..."):
            made = guard(c.upload, file.name, file.getvalue(), name or None)
        ss["dataset_id"], ss["uploads"] = made["id"], round_ + 1
        ss["flash"] = f"Added {made['name']}: {made['n_rows']:,} rows, {made['n_cols']} columns."
        if made.get("duplicate_of"):
            ss["flash"] += " You already had this exact file, so there are two copies now."
        st.rerun()

if not items:
    st.info(
        "No tables yet. To try it out, use `telco_churn.csv` from the project's `sample_data` "
        "folder."
    )
    st.stop()

by_id = {d["id"]: d for d in items}
ids = list(by_id)
label = {
    i: f"{d['name']}  \u00b7  {d['n_rows'] or 0:,} rows, {d['n_cols'] or 0} columns"
    for i, d in by_id.items()
}
current = ss.get("dataset_id")
with st.container(key="bar"):
    pick = st.selectbox(
        "Dataset", ids, index=ids.index(current) if current in ids else 0, format_func=label.get
    )
    ss["dataset_id"] = pick
    go("Train a model on it", "pages/2_New_Job.py", "New Job", type="primary")
    remove = st.button("Delete", key="quiet:delete")


def delete() -> None:
    c.delete_dataset(pick)
    del ss["dataset_id"]


if remove:
    confirm(
        "Delete this dataset?",
        f"This removes **{by_id[pick]['name']}** and every job and result made from it, for good.",
        "Delete dataset",
        "Keep it",
        delete,
        f"Deleted {by_id[pick]['name']}.",
    )

detail = guard(c.get_dataset, pick)
preview, schema, explore = st.tabs(["Preview", "Schema", "Explore"])
with preview:
    pv = guard(c.preview, pick)
    st.dataframe(
        pd.DataFrame(pv["rows"], columns=pv["columns"]), hide_index=True, use_container_width=True
    )
    st.caption(f"The first {len(pv['rows'])} rows.")
with schema:
    cols = pd.DataFrame(detail["schema"] or []).rename(columns=SCHEMA)
    if "Type" in cols:
        cols["Type"] = cols["Type"].replace(KIND)
    st.dataframe(cols, hide_index=True, use_container_width=True)
with explore:
    if detail.get("profile_summary"):
        eda_view.render(detail["profile_summary"], key=f"eda:{pick}")
    else:
        st.info("This dataset has no profile yet.")
