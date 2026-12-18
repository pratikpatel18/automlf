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
    for col in schema["raw_columns"]:
        if col["name"] not in df.columns:
            df[col["name"]] = np.nan
            warnings.append(f"column {col['name']!r} is missing: filled with NaN")
    tokens = {t.strip().lower() for t in cl["missing_tokens"]}
    if tokens:  # placeholder strings such as "" or "N/A" mean missing
        for c in df.columns:
            if df[c].dtype == object:
                hit = df[c].map(lambda v: isinstance(v, str) and v.strip().lower() in tokens)
                df[c] = df[c].mask(hit.astype(bool))
    for c in cl["numeric_text_columns"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for c, parts in cl["datetime_columns"].items():
        from automl_forge.core.transformers.datetime_features import datetime_parts

        df = pd.concat(
            [df.drop(columns=c), datetime_parts(pd.to_datetime(df[c], errors="coerce"), parts)],
            axis=1,
        )  # noqa: E501
    return df.reindex(columns=[c["name"] for c in schema["model_columns"]]), warnings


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
    out, warnings = predict_frame(pd.read_csv(args.input), model, schema)
    out.to_csv(args.output, index=False)
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)
    print(f"wrote {len(out)} predictions to {args.output}")


if __name__ == "__main__":
    main()
