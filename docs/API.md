# API Reference — AutoML Forge

Base URL: `http://localhost:8000/api/v1` · Swagger: `http://localhost:8000/docs` · ReDoc: `/redoc` (both disabled in prod, SECURITYCHECK.md S-WEB-7)
Format: JSON (UTF-8). Auth: `Authorization: Bearer <access_token>` unless marked **public**.
Related: [MENU_CARD.md](MENU_CARD.md) (request body of jobs) · [DATABASE.md](DATABASE.md)

---

## 0. Conventions

- **IDs:** UUIDv4.
- **Pagination:** `?limit=20&offset=0` (limit ≤ 100) → `{ "items": [...], "total": 57, "limit": 20, "offset": 0 }`.
- **Timestamps:** ISO-8601 UTC.
- **Errors:** RFC 7807 `application/problem+json`. Menu Card validation errors include the rule ID:
```json
{
  "type": "https://automlforge.dev/errors/validation",
  "title": "Invalid job configuration",
  "status": 422,
  "detail": "1 validation error",
  "errors": [
    { "rule": "V-07", "field": "preprocessing.target_transform",
      "message": "log1p requires a non-negative target; minimum is -12.5" }
  ],
  "instance": "/api/v1/jobs",
  "request_id": "b6f0c5b2-1c1e-4a8e-9a63-2f1d3a7c9e10"
}
```
- **Ownership:** another user's resource → **404** (not 403), to avoid ID enumeration. Admin-only routes → 403 for non-admins.
- **Rate limits (slowapi):**

| Endpoint | Limit | Keyed by |
|---|---|---|
| auth | 10/min | IP |
| `POST /datasets` | 20/hour | user |
| `POST /jobs/plan` | 30/min | user |
| `POST /jobs` | 30/hour | user |
| everything else | 300/min | user |

A limited request gets `429` with `Retry-After`. Behind Caddy the IP is the visitor's own (`X-Forwarded-For`); without a proxy, all visitors of the dashboard count as one. Every response carries `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY` and `Referrer-Policy: no-referrer` (plus HSTS in prod).

| Status | Meaning |
|---|---|
| 200 / 201 / 202 / 204 | OK / created / accepted (async) / no content |
| 400 | Malformed request |
| 401 | Missing / invalid / expired token |
| 403 | Authenticated but not admin (admin routes only) |
| 404 | Not found or not yours |
| 409 | State conflict (e.g. results before the job finished) |
| 413 | File too large |
| 415 | Unsupported file type |
| 422 | Validation error (Menu Card rules V-01…V-16) |
| 429 | Rate limited |
| 503 | Dependency down (`/ready`) |

---

## 1. Health (public)

| Method | Path | Response |
|---|---|---|
| GET | `/health` | `200 {"status": "ok", "version": "1.0.0"}` |
| GET | `/ready` | `200 {"status": "ready"}` or `503 {"status": "not_ready", "failing": ["minio"]}` (checks DB, MinIO, Prefect, MLflow) |

## 2. Auth

| Method | Path | Body → Response |
|---|---|---|
| POST | `/auth/register` (public) | `{email, password, full_name}` → `201 {id, email, full_name, role}` |
| POST | `/auth/login` (public) | `{email, password}` → `200 {access_token, refresh_token, token_type: "bearer", expires_in: 900}` |
| POST | `/auth/refresh` (public) | `{refresh_token}` → `200` new pair; the old refresh token is revoked |
| POST | `/auth/logout` | `{refresh_token}` → `204` |
| GET | `/auth/me` | → `200 {id, email, full_name, role}` |

- Password policy: 10 characters to 72 bytes (bcrypt limit), not in the common-password list, not equal to the email.
- `/auth/logout` requires the access token (to revoke only your own refresh token).
- Reusing an already-rotated refresh token returns `401` and revokes all of that user's refresh tokens.
- 5 failed logins → locked for 15 min, whoever typed them (SECURITYCHECK.md §5).
- Wrong email and wrong password return the same `401` message.

## 3. Datasets

### POST `/datasets` — multipart upload
Fields: `file` (required), `name` (optional).
```powershell
curl.exe -X POST http://localhost:8000/api/v1/datasets `
  -H "Authorization: Bearer $env:TOKEN" `
  -F "file=@sample_data/telco_churn.csv" -F "name=Telco Churn"
```
→ `201`
```json
{
  "id": "4c1d2e9a-7f3b-4a51-9d0e-2b6c1f0e9a11", "name": "Telco Churn", "file_format": "csv",
  "n_rows": 7043, "n_cols": 21, "size_bytes": 977501, "status": "ready",
  "schema": [{ "name": "customerID", "dtype": "object", "n_missing": 0, "n_unique": 7043 }],
  "duplicate_of": null,
  "created_at": "2026-12-16T17:20:11Z"
}
```
- The light profile is computed during upload and stored in `profile_summary`.
- Rejections: `415` wrong type or content not matching the extension, `413` over `MAX_UPLOAD_MB`, `422` unreadable file, too many rows/columns, nested Parquet columns, Brotli-compressed Parquet, XLSX with macros / external links / zip-bomb or XML-entity tricks.
- Only the first sheet of an XLSX is read. Upload rate limit (20/hour) arrives in Phase 22.
- Uploads are saved untouched; empty CSV fields become missing, but tokens like `NA` or `?` stay text until the Cleaner decides (Menu Card `missing_tokens`).
- `duplicate_of` holds the ID of an earlier dataset with the same SHA-256, if one exists (warning only).

| Method | Path | Description |
|---|---|---|
| GET | `/datasets` | List mine (paginated) |
| GET | `/datasets/{id}` | Metadata + schema + `profile_summary` |
| GET | `/datasets/{id}/preview?rows=100` | `{columns, rows}`; rows ≤ 500 |
| GET | `/datasets/{id}/target-suggestion?target=Churn` | `{task_type, n_classes, class_balance, imbalance_ratio, target_min, n_missing, warnings}`; `warnings` = `[{code, column, message}]`. `422` for an unknown column or a target with 1 or more than 50 classes (V-03) |
| DELETE | `/datasets/{id}` | Soft delete dataset + its jobs → `204` |

## 4. Options & Menu Card

| Method | Path | Description |
|---|---|---|
| GET | `/algorithms?task_type=binary` | Algorithm registry entries (MENU_CARD.md §8) |
| GET | `/metrics?task_type=binary` | Metric registry entries (MENU_CARD.md §10) |
| GET | `/options/menu?dataset_id=&target=` | Full Menu Card schema: sections, fields, choices, defaults, recommendations, disabled reasons, column table, presets and the models each one tries (MENU_CARD.md §15). Without `dataset_id`/`target`, returns the generic schema |
| GET | `/presets` | Built-in + my saved presets |
| GET | `/presets/{id}` | One saved preset |
| POST | `/presets` | Save `{name, config}` (partial JobConfig, validated) → `201` |
| PUT | `/presets/{id}` | Update → `200` |
| DELETE | `/presets/{id}` | → `204` |

`GET /metrics?task_type=binary` returns `[{key, display_name, task_types, greater_is_better, needs_proba, is_default_for}]` in menu order. Both endpoints need a login; an unknown `task_type` gives `422`. Algorithm entries also carry `explainer` (`TREE`/`LINEAR`/`KERNEL`).

`GET /algorithms?task_type=binary`:
```json
[
  { "key": "logistic_regression", "display_name": "Logistic Regression", "task_types": ["binary", "multiclass"],
    "speed": "fast", "interpretability": "high", "needs_scaling": true, "supports_class_weight": true,
    "max_train_rows": null, "description": "Linear baseline, very interpretable", "recommended": true },
  { "key": "svm", "display_name": "Support Vector Machine", "task_types": ["binary", "multiclass", "regression"],
    "speed": "slow", "interpretability": "low", "needs_scaling": true, "supports_class_weight": true,
    "max_train_rows": 20000, "description": "Strong on small/medium data", "recommended": false }
]
```

## 5. Jobs

### POST `/jobs/plan` — dry run (no compute job started)
- The preview runs the real Cleaner, Splitter and Preprocessor on at most 50,000 rows (stratified sample). Limits that depend on row count (V-08, W-03) use the real row count. `422` bodies list `errors: [{rule, message}]`; schema range errors (V-13/V-14/V-15) come back as `{field, message}`.
- `GET /options/menu` takes an optional `dataset_id` and `target`; `GET /presets` also returns `builtin` (what quick/balanced/thorough change). Saved presets cannot contain `dataset_id`, `target` or `name`.
- **Body:** a `JobConfig` (MENU_CARD.md §14).
- **Response:** `200` with the resolved plan (MENU_CARD.md §16), including `warnings` (W-xx). If any rule fails → `422` with the rule IDs.

### POST `/jobs` → `202 Accepted`
- **Body:** a `JobConfig`. The minimal body is `{"dataset_id": "...", "target": "Churn"}`; missing fields take `balanced` preset defaults.
- **Response:**
```json
{ "id": "9a7e4f10-2b9c-4d3e-8f61-7c5a0d2e1b33", "status": "queued", "preset": "balanced",
  "prefect_flow_run_id": "c3d1a2b4-…", "warnings": [], "queued_at": "2026-12-16T17:25:02Z" }
```
- **Validation:** all rules V-01…V-16 (MENU_CARD.md §13). V-03 and V-10 are first checked on the full dataset at submit time and re-checked on the real split by the Splitter.

| Method | Path | Description |
|---|---|---|
| GET | `/jobs?status=&dataset_id=` | List mine |
| GET | `/jobs/{id}` | Job, `config`, `resolved_plan` (once available), warnings |
| GET | `/jobs/{id}/status` | Lightweight polling payload (below) |
| POST | `/jobs/{id}/cancel` | `202`; `409` if already finished |
| POST | `/jobs/{id}/rerun` | New job with the identical `config` → `202` |
| DELETE | `/jobs/{id}` | Only if finished; removes artifacts → `204` |

Notes (as built):
- `POST /jobs` and `/rerun` return `422` with `errors: [{rule, message}]` for V-01…V-15 and for V-16 (too many queued/running jobs); `404` for a dataset that is not yours; `503` if the job could not be queued (nothing is kept). `cancel` ends a queued job at once; a running one gets a flag that the flow polls about once a second, so it turns `cancelled` a moment later. It returns the status payload. Rerun uses the stored `config` and re-runs the same validation and quota checks.
- A running job whose worker died is marked `failed` as soon as anyone reads or creates a job (ARCHITECTURE.md §4), so it can be rerun or deleted and no longer counts for V-16.
- `DELETE` also removes the job's files from storage (best effort: an object that cannot be deleted is logged, the job still goes). MLflow's copy of its models goes with the next daily cleanup (DATABASE.md §6).
- `DELETE /datasets/{id}` also deletes that dataset's finished jobs (and their files); queued or running ones are asked to cancel.

### GET `/jobs/{id}/status`
```json
{
  "id": "9a7e4f10-…", "status": "running", "elapsed_seconds": 214.3,
  "stages": [
    { "stage": "load", "status": "succeeded", "duration_seconds": 0.4 },
    { "stage": "profile", "status": "succeeded", "duration_seconds": 3.1 },
    { "stage": "clean", "status": "succeeded", "duration_seconds": 1.2 },
    { "stage": "split", "status": "succeeded", "duration_seconds": 0.2 },
    { "stage": "preprocess", "status": "succeeded", "duration_seconds": 0.3 },
    { "stage": "train", "status": "running", "progress": 0.5, "message": "2/4 algorithms done" },
    { "stage": "compare", "status": "pending" },
    { "stage": "explain", "status": "pending" },
    { "stage": "report", "status": "pending" },
    { "stage": "package", "status": "pending" }
  ],
  "models": [
    { "algorithm_key": "logistic_regression", "status": "succeeded", "trials_done": 50, "cv_mean": 0.842 },
    { "algorithm_key": "xgboost", "status": "running", "trials_done": 18, "best_cv_so_far": 0.846 }
  ]
}
```

## 6. Results
These need job status `succeeded` or `partial_success`, except `/profile`, `/eda`, `/cleaning-log` and `/plan`, which are available as soon as their stage has finished. Otherwise → `409`.

| Method | Path | Returns |
|---|---|---|
| GET | `/jobs/{id}/profile` | `profile.json` content |
| GET | `/jobs/{id}/eda` | `eda.json`: overview, univariate, missing values, target, feature-vs-target, association ranking, correlations, insights (Plotly figure specs) |
| GET | `/jobs/{id}/cleaning-log` | Ordered audit entries (`seq, stage, action, column, decided_by, reason, params, rows_affected`) |
| GET | `/jobs/{id}/plan` | `resolved_plan` (real decisions) |
| GET | `/jobs/{id}/leaderboard` | Ranked model runs + baseline + warnings |
| GET | `/jobs/{id}/evaluation/{algorithm_key}` | Metrics + Plotly JSON plots |
| GET | `/jobs/{id}/explainability?algorithm_key=` | Top features, Plotly JSON SHAP plots, local explanations (default: best model) |
| GET | `/jobs/{id}/report?format=pdf\|html` | `{url, expires_at}` presigned (10 min) |
| GET | `/jobs/{id}/artifacts` | Artifact list |

`GET /jobs/{id}/leaderboard`:
```json
{
  "metric": "roc_auc", "greater_is_better": true,
  "baseline": { "algorithm_key": "dummy", "test_score": 0.5 },
  "items": [
    { "rank": 1, "algorithm_key": "lightgbm", "cv_mean": 0.851, "cv_std": 0.009, "test_score": 0.857,
      "test_metrics": { "accuracy": 0.806, "f1": 0.612, "precision": 0.66, "recall": 0.57, "pr_auc": 0.67 },
      "fit_seconds": 41.2, "inference_ms_per_1k": 3.4, "model_size_bytes": 412331, "trials_done": 37,
      "best_params": { "num_leaves": 31, "learning_rate": 0.05 } }
  ],
  "failed": [],
  "warnings": []
}
```

`GET /jobs/{id}/cleaning-log` (excerpt):
```json
[
  { "seq": 2, "stage": "clean", "action": "normalize_missing", "column": "TotalCharges", "decided_by": "auto",
    "reason": "11 blank strings converted to missing", "params": { "tokens": [""] }, "rows_affected": 11 },
  { "seq": 3, "stage": "clean", "action": "coerce_numeric", "column": "TotalCharges", "decided_by": "auto",
    "reason": "99.8% of values parse as numbers", "params": { "parse_rate": 0.998 }, "rows_affected": null },
  { "seq": 6, "stage": "preprocess", "action": "impute", "column": "TotalCharges", "decided_by": "user",
    "reason": "Column override: median", "params": { "strategy": "median" }, "rows_affected": null }
]
```

## 7. Downloads

| Method | Path | Response |
|---|---|---|
| GET | `/jobs/{id}/download` | `200 {url, sha256, size_bytes, expires_at}`; the URL is a presigned MinIO link valid 10 min. `409` if the `package` stage hasn't succeeded. Each call writes an `export_download` audit event |

## 8. Deployments (Phase 23)

| Method | Path | Description |
|---|---|---|
| POST | `/jobs/{id}/deploy` | Deploy the best model → `201 {deployment_id, endpoint, api_key}` (key shown **once**) |
| GET | `/deployments` | List mine |
| GET | `/deployments/{id}` | Details + request count |
| POST | `/deployments/{id}/pause`, `/resume` | `200` |
| POST | `/deployments/{id}/rotate-key` | `200 {api_key}` (shown once) |
| DELETE | `/deployments/{id}` | `204` |
| GET | `/deployments/{id}/drift?window_days=7` | Drift summary JSON + presigned HTML report URL |

**Model server:** `POST http://localhost:8100/v1/predict/{deployment_id}`, header `X-API-Key: amf_…`
```json
{ "rows": [ { "gender": "Female", "tenure": 5, "MonthlyCharges": 70.35, "Contract": "Month-to-month" } ] }
```
→
```json
{ "predictions": [ { "label": "Yes", "probabilities": { "No": 0.31, "Yes": 0.69 } } ],
  "model_uri": "models:/job-9a7e4f10-…-best@champion", "latency_ms": 7.2, "warnings": ["3 missing columns filled as NaN"] }
```
- Max 1,000 rows per request (422 above that). A request body is limited to 10 MB and a key to 600 requests/min.
- Predictions are logged (inputs and outputs) for 30 days and feed the drift report; a response never contains the key.
- Drift needs at least 10 logged predictions in the window, otherwise `409`. `GET /deployments/{id}/drift` returns `{window_days, n_reference, n_current, dataset_drift, share_drifted, drifted_columns, columns, report_url}`.
- Schema from `feature_schema.json`:
  - missing columns → NaN (imputed by the pipeline) + warning
  - unknown columns → ignored
  - wrong types → `422`
  - text that is not a number or a date where the training data had one → missing + warning
- Wrong or paused key → `401`.

## 9. Admin (role `admin`)

| Method | Path | Description |
|---|---|---|
| GET | `/admin/users` | List users |
| PATCH | `/admin/users/{id}` | `{is_active?, role?}` |
| GET | `/admin/jobs?status=running` | All users' jobs |
| GET | `/admin/stats` | Users, datasets, jobs by status, storage used, average job duration |

## 10. Router ↔ phase map

| Router / endpoints | Phase |
|---|---|
| `health` | 1 (`/health`), 2 (`/ready`) |
| `auth` | 3 |
| `datasets` (upload, list, get, preview, delete) | 4 |
| `datasets/{id}/target-suggestion` | 6 |
| `algorithms`, `metrics` | 9 |
| `options/menu`, `presets`, `jobs/plan` | 10 |
| `jobs` (create, list, get, status, cancel, rerun, delete) | 19 |
| results + `download` | 19 |
| `admin` | 22 |
| `deployments` + model server | 23 |
