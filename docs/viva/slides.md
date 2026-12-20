---
marp: true
title: AutoML Forge
paginate: true
---

# AutoML Forge

No-code AutoML for tabular data, without hiding the decisions it makes.

Final Year B.Tech Project · Computer Science (AI/ML)

---

## The problem

- Every new dataset needs the same steps: inspect, clean, encode, scale, train, tune, compare, explain.
- By hand it is slow and error-prone. **Data leakage** is the classic silent mistake.
- AutoML libraries are for programmers, and they hide what they did to your data.

---

## The solution

1. Upload a CSV, Excel or Parquet file and see its EDA at once.
2. Fill in the **Menu Card**, or leave everything on Auto.
3. **Preview the plan**: every column, every step, and why.
4. Run it and watch the 10 stages live.
5. Explore the results; download one ZIP that runs anywhere.
6. Optionally deploy the best model, with drift monitoring.

---

## Architecture

```
Browser ─► Streamlit UI ─► FastAPI API ─► Prefect ─► Worker (10-stage ML flow)
                              │                        │
                              ├─► PostgreSQL ◄─────────┤
                              ├─► MinIO (files) ◄──────┤
API client ─► Model server ◄──┴── drift ───            └─► MLflow (runs + champion)
```

- The API validates, stores and submits; it never trains.
- A Prefect worker runs the pipeline; MLflow keeps runs and the champion model.
- The model server loads the champion and logs every prediction for drift.

---

## What makes it different

| | |
|---|---|
| Plan preview | decisions are visible before compute is spent |
| Audit log with `decided_by` | every change has an owner: you, an auto rule or the system |
| Leakage-safe | stateful steps are fitted inside the pipeline, on training folds only |
| Plugin registries | a new algorithm is one file and appears in the menu |
| Same code to serve | the deployed model uses the exported `predict.py` |

---

## Demo

Telco Customer Churn · 7,043 rows · target `Churn`

Upload → EDA → Menu Card → plan → run → results → ZIP → deploy → drift

![w:520](../screenshots/new_job.png) ![w:520](../screenshots/results.png)

---

## Results

| Dataset | Metric | Score | Best model |
|---|---|---|---|
| Titanic | ROC AUC | 0.857 | XGBoost |
| Telco Churn | ROC AUC | 0.844 | LightGBM |
| Adult Income | ROC AUC | 0.933 | LightGBM |
| House Prices | RMSE | 28,999 | LightGBM |
| Wine Quality | F1 macro | 0.286 | Random forest |

`balanced` preset, 5-minute tuning budget, held-out test split.
Wine: 1,177 duplicate rows removed, so test rows do not leak into training.

---

## Quality

- 662 unit, property and leakage tests; 126 integration tests on the real stack
- Golden floors for five datasets; 20-user load test, 0 failures
- Security: bcrypt, rotating refresh tokens, per-user rate limits, upload checks, keys stored as hashes only
- CI: lint, types, tests, pip-audit, gitleaks, trivy

---

## Extending it live

- **Add CatBoost:** one plugin file → it appears in the Menu Card (WALKTHROUGH Part C).
- **Add quantile scaling:** one processing option (MENU_CARD.md §17).

---

## Limits and next steps

- One VM, one model-server process; rate-limit counters per process (Redis next).
- Tabular data only: binary, multiclass, regression.
- Bonus phase: an Insight Agent that writes "key findings" from aggregates only.

---

# Thank you

Questions?
