"""Upload, preview, inspect and delete datasets."""

import pandas as pd
import streamlit as st

from automl_forge.ui.components import eda_view
from automl_forge.ui.session import guard, require_login

st.set_page_config(page_title="Datasets - AutoML Forge", layout="wide")
c = require_login()
st.title("Datasets")

with st.expander("Upload a dataset", expanded=not st.session_state.get("dataset_id")):
    file = st.file_uploader("CSV, Excel or Parquet", type=["csv", "xlsx", "parquet"])
    name = st.text_input("Name (optional)")
    if st.button("Upload", disabled=file is None) and file is not None:
        made = guard(c.upload, file.name, file.getvalue(), name or None)
        st.session_state["dataset_id"] = made["id"]
        if made.get("duplicate_of"):
            st.info("You already uploaded this exact file; it was added again as a new copy.")
        st.success(f"Uploaded {made['name']}: {made['n_rows']:,} rows, {made['n_cols']} columns.")

items = guard(c.list_datasets)
if not items:
    st.info("No datasets yet. Upload one above.")
    st.stop()

ids = [d["id"] for d in items]
label = {
    d["id"]: f"{d['name']} ({d['n_rows'] or '?'} rows x {d['n_cols'] or '?'} cols)" for d in items
}
current = st.session_state.get("dataset_id")
pick = st.selectbox(
    "Dataset", ids, index=ids.index(current) if current in ids else 0, format_func=label.get
)
st.session_state["dataset_id"] = pick
detail = guard(c.get_dataset, pick)

preview, schema, explore = st.tabs(["Preview", "Schema", "Explore"])
with preview:
    pv = guard(c.preview, pick)
    st.dataframe(
        pd.DataFrame(pv["rows"], columns=pv["columns"]), hide_index=True, use_container_width=True
    )
with schema:
    st.dataframe(pd.DataFrame(detail["schema"] or []), hide_index=True, use_container_width=True)
with explore:
    if detail.get("profile_summary"):
        eda_view.render(detail["profile_summary"], key=f"eda:{pick}")
    else:
        st.info("This dataset has no profile yet.")

st.success("Next: open **New Job** in the sidebar to train a model on this dataset.")
with st.expander("Delete this dataset"):
    st.warning("This also deletes the jobs and results made from it.")
    if st.checkbox("I understand", key=f"confirm:{pick}") and st.button("Delete dataset"):
        guard(c.delete_dataset, pick)
        st.session_state.pop("dataset_id", None)
        st.rerun()
