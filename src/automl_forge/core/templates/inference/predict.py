#!/usr/bin/env python
"""Score new rows with the exported pipeline.

    python predict.py --input new.csv --output preds.csv

`new.csv` has the same columns as the file you trained on (without the target). Missing columns
are filled with NaN and the pipeline imputes them; extra columns are ignored.

SECURITY: model files are joblib (pickle) files. Loading one runs code. Only load model files you
trust, such as the ones in the ZIP you exported yourself.
"""

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the vendored `automl_forge` package the pipeline was pickled with

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from automl_forge.core.transformers.category_text import category_text  # noqa: E402
from automl_forge.core.transformers.datetime_features import (  # noqa: E402
    datetime_parts,
    parse_datetimes,
)

ROOT = HERE.parent


def load(model_path=None, schema_path=None):
    model_path = Path(model_path or ROOT / "model" / "best_pipeline.joblib")
    schema_path = Path(schema_path or ROOT / "model" / "feature_schema.json")
    model = joblib.load(model_path)
    if os.environ.get("AUTOML_SELFTEST"):  # the export self-test: no fallback to a dev install
        for name, mod in list(sys.modules.items()):
            f = getattr(mod, "__file__", None)
            if name.split(".")[0] == "automl_forge" and f and HERE not in Path(f).resolve().parents:
                raise SystemExit(f"{name} was loaded from {f}, not from the vendored copy")
    return model, json.loads(schema_path.read_text(encoding="utf-8"))


def prepare(df, schema):
    """Raw rows -> the cleaned feature table the pipeline was trained on. Returns (X, warnings)."""
    cl, warnings = schema["cleaning"], []
    df = df.copy()
    # data/cleaned_dataset.csv holds the parts of a date (signup_month, ...) instead of the date
    parts_of = {c: [f"{c}_{p}" for p in parts] for c, parts in cl["datetime_columns"].items()}
    ready = {c: cols for c, cols in parts_of.items()
             if c not in df.columns and set(cols) <= set(df.columns)}  # fmt: skip
    for col in schema["raw_columns"]:
        if col["name"] not in df.columns and col["name"] not in ready:
            df[col["name"]] = np.nan
            warnings.append(f"column {col['name']!r} is missing: filled with NaN")
    tokens = {t.strip().lower() for t in cl["missing_tokens"]}
    if tokens:  # placeholder strings such as "" or "N/A" mean missing
        for c in df.columns:
            if df[c].dtype == object:
                hit = df[c].map(lambda v: isinstance(v, str) and v.strip().lower() in tokens)
                df[c] = df[c].mask(hit.astype(bool))

    def converted(c, new, kind):
        if lost := int(df[c].notna().sum() - new.notna().sum()):
            warnings.append(f"column {c!r}: {lost} values are not {kind}: treated as missing")
        return new

    # .get(): the model server also runs this file for models exported before these keys existed
    numeric = cl.get("number_columns", cl["numeric_text_columns"])
    for c in [*numeric, *(col for cols in ready.values() for col in cols)]:
        if c in df.columns:
            numbers = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
            df[c] = converted(c, numbers, "numbers")
    for c in cl.get("text_columns", []):  # a file that holds only 0 and 1 arrives as numbers
        df[c] = category_text(df[[c]])[c]
    for c, parts in cl["datetime_columns"].items():
        if c in ready:
            continue
        fmt = cl.get("datetime_formats", {}).get(c)
        times = converted(c, parse_datetimes(category_text(df[[c]])[c], fmt), "dates")
        rest = df.drop(columns=[c, *parts_of[c]], errors="ignore")
        df = pd.concat([rest, datetime_parts(times, parts)], axis=1)
    return df.reindex(columns=[c["name"] for c in schema["model_columns"]]), warnings


def read(path, schema):
    """A CSV the way the upload reads it: UTF-8 or the cp1252 of older Excel files, only empty
    cells are missing (a category may be called "None"), and codes such as 00501 stay text."""
    try:
        Path(path).read_text(encoding="utf-8")
        enc = "utf-8-sig"
    except UnicodeDecodeError:
        enc = "cp1252"
    opts = {
        "encoding": enc,
        "encoding_errors": "replace",
        "keep_default_na": False,
        "na_values": [""],
    }
    heads = {s: [str(c).strip() for c in pd.read_csv(path, sep=s, nrows=0, **opts).columns]
             for s in ",;\t|"}  # fmt: skip
    known = {c["name"] for c in schema["raw_columns"]}
    sep = max(heads, key=lambda s: len(known.intersection(heads[s])))  # shows most of our columns
    text = dict.fromkeys(schema["cleaning"].get("read_as_text", []), str)
    return pd.read_csv(
        path, sep=sep, header=0, names=heads[sep], dtype=text, low_memory=False, **opts
    )


def predict_frame(df, model, schema):
    X, warnings = prepare(df, schema)
    pred = model.predict(X)
    classes = schema.get("classes")
    out = pd.DataFrame({"prediction": [classes[int(i)] for i in pred] if classes else pred})
    if classes and hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X)
            for i, c in enumerate(classes):
                out[f"proba_{c}"] = proba[:, i]
        except AttributeError:  # e.g. an SVC trained without probabilities
            pass
    return out, warnings


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--model", type=Path, help="default: ../model/best_pipeline.joblib")
    ap.add_argument("--schema", type=Path, help="default: ../model/feature_schema.json")
    args = ap.parse_args(argv)
    model, schema = load(args.model, args.schema)
    out, warnings = predict_frame(read(args.input, schema), model, schema)
    out.to_csv(args.output, index=False)
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)
    print(f"wrote {len(out)} predictions to {args.output}")


if __name__ == "__main__":
    main()
