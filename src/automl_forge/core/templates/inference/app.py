"""Minimal prediction server:  uvicorn app:app --port 8000   (needs fastapi and uvicorn).

POST /predict  {"rows": [{"col": value, ...}, ...]}  ->  predictions, up to 1,000 rows.
"""

from typing import Any

import pandas as pd
import predict
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="AutoML Forge model")
MODEL, SCHEMA = predict.load()


class Rows(BaseModel):
    rows: list[dict[str, Any]] = Field(min_length=1, max_length=1000)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict_rows(body: Rows) -> dict[str, Any]:
    try:
        out, warnings = predict.predict_frame(pd.DataFrame(body.rows), MODEL, SCHEMA)
    except Exception as exc:  # bad types in a row: report, do not crash the server
        raise HTTPException(422, f"could not score these rows: {exc}") from exc
    return {"predictions": out.to_dict(orient="records"), "warnings": warnings}
