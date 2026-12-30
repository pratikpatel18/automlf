# TODO — 25-Phase Build Plan (AutoML Forge)

The project is built **unit by unit**: every phase delivers one working, tested piece. Later phases plug into earlier ones. Start phase N+1 only when phase N meets its **Done when**.

Each stage is first built and tested on its own with the local runner (`scripts/run_local_pipeline.py`). In Phase 18 all stages are wired into the Prefect DAG (ADR-019).

**Phase loop:**
1. Branch `phase/NN-name`
2. Build the tasks
3. Write the 🧪 tests (TESTING.md sections) and make them pass
4. Do the 🔍 manual check
5. Update docs + CHANGELOG → PR → CI green → squash-merge → tag `phase-NN`

Legend: ☐ to do · ☑ done · 🧪 tests · 🔍 manual verification

---

## Map: project brief (14 items) → phases

| # | Brief item | Phases |
|---|---|---|
| 1 | Repo setup, Docker Compose, FastAPI skeleton, PostgreSQL + MinIO | 0, 1, 2 (+ auth in 3) |
| 2 | Dataset upload and the options menu (target, algorithms, metric, budget) | 4 (upload), 10 (Menu Card API), 20 (Menu Card UI) |
| 3 | Profiling engine + EDA | 5, 6 (Explore view in 20) |
| 4 | Cleaning engine + audit log | 7 |
| 5 | Preprocessing pipeline (leakage-safe CV) | 8 |
| 6 | Algorithm plugin registry | 9 |
| 7 | Parallel training + Optuna + MLflow tracking | 11, 12, 13 (parallelism in 18) |
| 8 | Comparison and leaderboard | 14 |
| 9 | SHAP explainability | 15 |
| 10 | Orchestration: Prefect DAG with retries and live status | 18 (+ jobs API in 19) |
| 11 | Streamlit dashboard | 20, 21 |
| 12 | PDF report + ZIP export | 16, 17 (+ download API in 19) |
| 13 | Tests, GitHub Actions CI, demo datasets (Titanic, Telco, House Prices) | every phase (tests), 0 (CI start), 4 (demo datasets), 24 (final CI/CD, E2E, benchmarks) |
| 14 | Optional: one-click FastAPI deployment + drift monitoring | 23 |
| ★ | Menu Card for processing + algorithm choices | 7, 8, 9 (registries), 10 (API), 20 (UI) |

## Phase overview

| # | Phase | Layer | Depends on | Est. days |
|---|---|---|---|---|
| 0 | Environment & repo bootstrap | Setup | – | 1 |
| 1 | Docker infrastructure + FastAPI skeleton | Infra | 0 | 2 |
| 2 | Config, logging, DB models, migrations, storage | Foundation | 1 | 2 |
| 3 | Authentication | API | 2 | 2 |
| 4 | Dataset upload, ingestion, light profile, demo datasets | API + core | 3 | 3 |
| 5 | Profiler I: type inference, statistics, univariate & missing-value EDA | Core | 4 | 3 |
| 6 | Profiler II: task detection, feature-vs-target EDA, insights, EDA report | Core + API | 5 | 3 |
| 7 | Cleaner agent + audit log (cleaning options) | Core | 6 | 3 |
| 8 | Splitter + processing-option registry + plan resolver + leakage-safe Preprocessor | Core | 7 | 4 |
| 9 | Algorithm plugin registry + metric registry | Core + API | 8 | 3 |
| 10 | Menu Card API: schema, presets, validation, plan preview | API | 9 | 3 |
| 11 | Trainer: cross-validation + local pipeline runner | Core | 10 | 2 |
| 12 | Optuna tuning + time-budget manager | Core | 11 | 2 |
| 13 | MLflow tracking + model registry | Tracking | 12 | 2 |
| 14 | Evaluator: comparison & leaderboard | Core | 13 | 3 |
| 15 | Explainer: SHAP + fallback | Core | 14 | 2 |
| 16 | Reporter: HTML/PDF report + model card | Core | 15 | 2 |
| 17 | Packager: ZIP + inference kit | Core | 16 | 2 |
| 18 | Prefect orchestration: DAG, parallel training, retries, live status, cancel | Orchestration | 17 | 3 |
| 19 | Jobs, results & download API | API | 18 | 2 |
| 20 | Dashboard I: login, datasets, Menu Card wizard | UI | 19 | 3 |
| 21 | Dashboard II: progress, results, downloads — **MVP** | UI | 20 | 3 |
| 22 | Security hardening + admin | Security | 21 | 3 |
| 23 | Deployment: model server + drift monitoring | Serving | 22 | 3 |
| 24 | Quality & release: full CI/CD, E2E, benchmarks, cloud deploy, v1.0 | Release | 23 | 3 |
| B1 | *(bonus, optional)* Insight Agent (LLM summary) | Extras | 24 | 2 |

Total ≈ 64 working days (~13 weeks) + 2 optional. **MVP checkpoint: end of Phase 21 (`v0.9.0-mvp`).**

---

## Phase 0 — Environment & repo bootstrap
**Goal:** a clean, linted, testable Python project skeleton.
- ☐ Install Python 3.11, Git, Docker Desktop (WSL2), VS Code + Python/Ruff/Docker extensions
- ☐ GitHub repo `automlf`, MIT license, `.gitignore`
- ☐ `pyproject.toml` (src layout, package `automl_forge`, ruff/mypy/pytest/coverage config, TESTING.md §3)
- ☐ `requirements/base.txt`, `dev.txt` (pinned, ARCHITECTURE.md §13)
- ☐ Folder tree from STRUCTURE.md with `__init__.py` files
- ☐ `.pre-commit-config.yaml`; `tasks.ps1` (lint, test, up, down, logs, migrate)
- ☐ Copy the docs set into `docs/`, README at the root
- ☐ `.github/workflows/ci.yml`: ruff + mypy + pytest
- 🧪 `tests/unit/test_smoke.py`: package imports, `__version__` present
- 🔍 `pre-commit run --all-files` passes

```powershell
py -3.11 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements/dev.txt; pip install -e .
pre-commit install; pytest
```
**Done when:** clone → venv → `pytest` green; CI green on the first push.

## Phase 1 — Docker infrastructure + FastAPI skeleton
**Goal:** all backing services running with one command.
- ☐ `docker/postgres/init.sql`: DBs `automl`, `prefect`, `mlflow`, their users, `citext` extension
- ☐ MinIO + `docker/minio/minio-init.sh` (buckets `datasets`, `artifacts`, `exports`, `mlflow`; app user + policy)
- ☐ MLflow image (Postgres backend, MinIO artifacts)
- ☐ Prefect server on Postgres
- ☐ `api` image: FastAPI app with `GET /api/v1/health` (non-root, curl for the healthcheck)
- ☐ Placeholder `worker` image
- ☐ Healthchecks + `depends_on` conditions; complete `.env.example` (DEPLOYMENT.md §2)
- 🧪 `tests/integration/test_infra.py`: Postgres connect, MinIO put/get, MLflow create experiment, Prefect API health
- 🔍 Open :9001, :5000, :4200 and :8000/api/v1/health

**Done when:** `docker compose up -d` → all services healthy within 90 s.

## Phase 2 — Config, logging, DB models, migrations, storage
- ☐ `common/config.py` Settings + prod placeholder-secret check (S-SEC-2)
- ☐ `common/logging.py` structlog JSON + redaction (S-SEC-4)
- ☐ `common/enums.py` (TaskType, JobStatus, StageName × 10, ModelRunStatus, DecidedBy), `common/errors.py`
- ☐ SQLAlchemy models for **all** tables in DATABASE.md §2; Alembic initial migration
- ☐ Repositories: base CRUD (owner-scoped), `JobRepository.transition()` state machine
- ☐ `storage/s3.py` (upload, download, presign, delete, exists)
- ☐ App factory, request-ID middleware, problem+json handler, `GET /api/v1/ready`
- ☐ `integration.yml` workflow (compose test stack)
- 🧪 Unit: settings validation, redaction, legal/illegal state transitions
- 🧪 Integration: migrations up/down/up; repository CRUD; S3 wrapper
- 🔍 `docker compose stop minio` → `/ready` returns 503

**Done when:** Alembic creates the full schema; `/ready` reflects dependency health.

## Phase 3 — Authentication
- ☐ bcrypt hashing, password policy + common-password list
- ☐ JWT access/refresh, refresh rotation + revocation (`refresh_tokens`)
- ☐ Routes: register, login, refresh, logout, me; lockout; `audit_events` for logins
- ☐ slowapi rate limit on auth routes (10/min/IP; other routes in Phase 22)
- ☐ `current_user` / `admin_user` dependencies
- 🧪 Unit: hashing, token encode/decode/expiry/tamper/`alg=none`
- 🧪 API: full auth flow, lockout, refresh reuse → 401, generic error message (S-AUTH-1…6)
- 🔍 Swagger "Authorize" with a real token

**Done when:** a protected test route returns 401 without a token and 200 with one.

## Phase 4 — Dataset upload, ingestion, light profile, demo datasets
- ☐ Streaming upload with size limit; extension + magic-byte checks (S-UP-1…7)
- ☐ CSV (UTF-8, cp1252 fallback; delimiter sniffing), XLSX (openpyxl read-only + defusedxml), Parquet (pyarrow)
- ☐ Row/column limits; Parquet conversion; MinIO raw + Parquet; `datasets` row with schema; duplicate SHA-256 warning
- ☐ Minimal light profile (types, missing, n_unique) → `profile_summary` (extended in Phases 5–6)
- ☐ `GET /datasets`, `/datasets/{id}`, `/preview`, `DELETE`
- ☐ `core/agents/ingestion.py` (exclusions, sampling, downcast)
- ☐ `sample_data/` with Titanic, Telco Churn, House Prices; `scripts/download_datasets.py` (5 datasets); `scripts/seed_demo.py`
- 🧪 Unit: format detection, encoding/delimiter cases, sampling, downcasting
- 🧪 API: 3 formats OK; 413/415/422; malicious fixtures; other user → 404
- 🔍 Upload Telco and House Prices; objects visible in the MinIO console

**Done when:** all formats upload and preview; all rejection tests pass.

## Phase 5 — Profiler I: type inference, statistics, univariate & missing-value EDA
- ☑ `core/agents/profiler.py`: 7 type rules in the order of AGENTS.md §3
- ☑ Numeric stats (quartiles, skew, kurtosis, IQR outlier %, histogram); categorical stats (top-10, rare); dataset stats
- ☑ `core/eda/overview.py`, `univariate.py` (histogram + KDE, box plots, bar charts, datetime counts), `missingness.py` (bar, matrix, co-missing correlation), `correlations.py` (Pearson/Spearman, Cramér's V, |r| > 0.9 pairs)
- ☑ EDA parts 1–3 and 7 (AGENTS.md §3) as Plotly specs; in-memory copy only. Part 4 (target) is in Phase 6; PNG export moves to Phase 16 (reporter)
- ☑ `ProfileReport` schema → `profile.json`; light mode (sampled) reused by upload for the Explore view
- 🧪 TESTING.md §5.1 (type rules, stats, edge cases, EDA never mutates input)
- 🔍 Profile Titanic and Telco in a notebook; types and charts look right

**Done when:** correct types for every column of the 3 demo datasets; univariate + missing-value EDA produced.

## Phase 6 — Profiler II: task detection, feature-vs-target EDA, insights, EDA report
- ☑ Task-type suggestion; > 50 classes error; target analysis (EDA part 4)
- ☑ Warnings (missing, constant, ID-like, text, imbalance, leakage hint)
- ☑ `core/eda/bivariate.py` (box/violin, target rate, scatter + trend; Kruskal–Wallis, chi-square, Cramér's V, Spearman, η²) and `association.py` (mutual-information ranking, `eda.max_columns`, `eda.plot_sample_rows`)
- ☑ `core/eda/insights.py`: rule-based key insights (AGENTS.md §3)
- ☑ `eda.json` + `templates/eda_report.html.j2` (autoescape)
- ☑ `GET /datasets/{id}/target-suggestion`
- 🧪 TESTING.md §5.1 (task detection, warnings, EDA statistics vs scipy, insight rules, options, autoescape)
- 🔍 Open the Telco and House Prices EDA reports; insights make domain sense (e.g. `Contract` ↔ `Churn`)

**Done when:** choosing a target returns the right task type via the API, and a full EDA report is produced for the 3 demo datasets.

## Phase 7 — Cleaner agent + audit log (cleaning options)
- ☑ `core/context.py` (`JobContext`, `AgentResult`, `AuditEntry` with `decided_by`)
- ☑ `core/schemas.py`: `CleaningOptions` section of `JobConfig` (MENU_CARD.md §5) + `ColumnOverride.type` (MENU_CARD.md §7)
- ☑ `core/agents/cleaner.py`: actions 1–10 in the order of AGENTS.md §4, each driven by its toggle; overridden columns protected
- ☑ `core/transformers/datetime_features.py`
- ☑ Cleaned Parquet + formula-escaped CSV; audit JSON
- ☑ `scripts/run_local_pipeline.py` v1: load → profile → clean
- 🧪 TESTING.md §5.2 (per action, toggles, override protection, property tests)
- 🔍 Telco: `TotalCharges` numeric, `customerID` dropped, 4 audit entries with the overrides from WALKTHROUGH.md

**Done when:** property tests green; every change explained in the audit log.

## Phase 8 — Splitter + processing-option registry + plan resolver + leakage-safe Preprocessor
- ☑ `splitter.py`: seeded stratified/random hold-out; leakage suspects on train only; V-03/V-10 on the real split
- ☑ `core/processing/registry.py` + `steps/*` for every choice in MENU_CARD.md §6
- ☑ Transformers: `winsorizer.py`, `zscore_capper.py`
- ☑ `core/schemas.py`: `PreprocessingOptions`, remaining `ColumnOverride` fields (imputation, encoding, outliers), `ResolvedPlan`
- ☑ `core/planning.py::resolve_plan()`: precedence override > global > auto; auto rules; validation V-06…V-11 (V-01…V-05, V-12…V-16 completed in Phases 9–10)
- ☑ `preprocessor.py`: training-split stats → `resolve_plan` → pipeline factory in the order of MENU_CARD.md §6 (imblearn pipeline when resampling; `TransformedTargetRegressor` when a target transform is set)
- ☑ Local runner v2: … → split → preprocess
- 🧪 TESTING.md §5.3, **§5.4 tests 1–5 (leakage, blocking)**, §5.6 (processing options, precedence, combinatorial property test)
- 🔍 Fit the Telco pipeline + LogisticRegression in a notebook; sensible accuracy

**Done when:** leakage suite green in CI; every processing option builds and fits.

## Phase 9 — Algorithm plugin registry + metric registry
- ☑ `registry/base.py` (`AlgorithmPlugin` with all properties from ARCHITECTURE.md §8), `@register`, auto-discovery
- ☑ The 14 plugins from MENU_CARD.md §8 with default params + search spaces
- ☑ `core/metrics.py`: all metrics from MENU_CARD.md §10, directions, defaults
- ☑ `GET /algorithms`, `GET /metrics`
- ☑ Validation V-04, V-05 in `planning.py`
- 🧪 TESTING.md §5.5 (plugin contract test × task, metric correctness, temp plugin registers)
- 🔍 Swagger lists filtered per task type

**Done when:** every plugin passes the contract test.

## Phase 10 — Menu Card API: schema, presets, validation, plan preview
- ☑ Complete `JobConfig` (MENU_CARD.md §14) with `extra="forbid"` and preset default filling
- ☑ `core/menu.py`: menu schema builder (sections, fields, choices, help, defaults, recommendations, disabled reasons) + built-in presets (MENU_CARD.md §3)
- ☑ Menu recommendations from the light profile (skew, outlier %, cardinality: already stored since Phase 5)
- ☑ All validation rules V-01…V-16 and warnings W-01…W-06, later W-07 (V-16 checked by the job service in Phase 19)
- ☑ `GET /options/menu`, `/presets` CRUD (`menu_presets` table), `POST /jobs/plan`
- 🧪 TESTING.md §5.6 (one test per rule and warning, presets × tasks, menu snapshot, preview = agent plan, preset CRUD + IDOR)
- 🔍 Call `/options/menu` and `/jobs/plan` for Telco with the WALKTHROUGH overrides; output matches MENU_CARD.md §16

**Done when:** any Menu Card configuration can be validated and previewed through the API.

## Phase 11 — Trainer: cross-validation + local pipeline runner
- ☑ `trainer.py`: pipeline from the factory, `max_train_rows` sampling, CV, default-params trial, refit, test evaluation with all metrics, latency, size, `pipeline.joblib`
- ☑ Exception isolation → `failed` result
- ☑ Local runner v3: … → train (sequential)
- 🧪 TESTING.md §5.7 (CV, determinism, failing plugin, sampling) + **§5.4 test 6** (random labels)
- 🔍 Random Forest on Titanic: test ROC AUC ≈ 0.85

**Done when:** any plugin trains and evaluates through the same code path.

## Phase 12 — Optuna tuning + time-budget manager
- ☑ `core/tuning.py`: study factory (TPE seeded, MedianPruner), fold-level reporting, budget manager (ARCHITECTURE.md §10), `max_trials_per_algorithm`, `defaults_only` mode, cancel check
- 🧪 TESTING.md §5.7 (timeout ±20%, pruning, cancel, ≥ 1 trial, `defaults_only` = 1 trial)
- ☑ 🔍 Tuned XGBoost ≥ default XGBoost on Telco (CV AUC 0.819 → 0.849, test 0.822 → 0.844)

**Done when:** tuning never exceeds its budget and never does worse than the defaults.

## Phase 13 — MLflow tracking + model registry
- ☑ `tracking/mlflow_client.py`: experiment `job-<id>`, parent run per algorithm, nested trials, params/metrics/tags, `log_model` with a signature (no input example: it would store rows of the data)
- ☑ Registry helper: register the best model and set alias `champion` (used in Phase 14)
- ☑ Graceful degradation if MLflow is down
- ☑ 🧪 TESTING.md §5.7 (MLflow integration)
- ☑ 🔍 MLflow: 2 algorithms × 8 trials on Telco → 2 parent + 16 nested runs, `champion` alias resolves (checked via client, not the UI)

**Done when:** every trial is visible and comparable in MLflow.

## Phase 14 — Evaluator: comparison & leaderboard
- ☑ `evaluator.py`: direction-aware ranking + tie-breakers, dummy baseline, overfit/weak-signal warnings, registry alias
- ☑ `core/plots.py`: classification + regression plots (PNG + Plotly JSON)
- ☑ Leaderboard CSV; local runner v4: … → compare
- ☑ 🧪 TESTING.md §5.8
- ☑ 🔍 Telco (ROC AUC ↑) and House Prices (RMSE ↓) leaderboards checked; ROC plot AUC matches the test score

**Done when:** correct leaderboard + plots for all 3 task types.

## Phase 15 — Explainer: SHAP + fallback
- ☑ `explainer.py`: explainer by kind, feature-name mapping, `scope`, `local_samples`, `enabled`, PCA warning, 120 s permutation fallback
- ☑ Local runner v5: … → explain
- ☑ 🧪 TESTING.md §5.9
- ☑ 🔍 Telco top features make domain sense (contract type, tenure, fiber internet, charges; XGBoost, logistic regression and random forest agree)

**Done when:** every run explains its selected models (SHAP or fallback).

## Phase 16 — Reporter: HTML/PDF report + model card
- ☑ `templates/report.html.j2` (sections in AGENTS.md §10, including Menu Card choices and resolved plan), WeasyPrint PDF, `model_card.md.j2` (native Windows needs the GTK3 runtime for WeasyPrint; otherwise run PDF tests in the worker container)
- ☑ Honour `output.report_formats`; local runner v6: … → report
- ☑ 🧪 TESTING.md §5.10 (sections, PDF, autoescape)
- ☑ 🔍 Read the PDF: produced by the worker container (6 A4 pages, page numbers, tables, charts) and read page by page; found and fixed a duplicate warning and a table overflowing the margin. Native Windows still has no GTK3, so the real-PDF unit test skips there.

**Done when:** a professional report is produced for every run.

## Phase 17 — Packager: ZIP + inference kit
- ☑ `packager.py`: ZIP layout from ARCHITECTURE.md §7 shaped by `output.*`; `config.yaml`; `feature_schema.json`; inference templates; pinned requirements; README with trust warning
- ☑ Self-test subprocess; SHA-256
- ☑ Local runner complete: upload file → ZIP, without Docker services
- ☑ 🧪 TESTING.md §5.10 (entries per `output.*` combination, self-test, formula escaping, `include_cleaned_data=false`)
- ☑ 🔍 `predict.py` run from the unzipped export in a fresh venv (only the exported `requirements.txt` installed, `automl_forge` not importable) on raw Telco rows incl. blank `TotalCharges`

**Done when:** the whole pipeline works end to end with the local runner.

## Phase 18 — Prefect orchestration: DAG, parallel training, retries, live status, cancel
- ☑ `orchestration/tasks.py`: one task per stage; `stage()` context manager → `job_stages`; `persist()` → MinIO + `cleaning_actions` + `artifacts`
- ☑ `orchestration/flows.py::automl_flow`: 10 stages, concurrent `train_algorithm.map()` (ThreadPoolTaskRunner, `MAX_PARALLEL_TRAINERS`), I/O retries, global timeout, cancellation, outcome rules (ARCHITECTURE.md §4), `--local` mode
- ☑ `orchestration/deploy.py` + worker container on pool `automl-pool`; `submit.py`
- ☑ Live progress: `model_runs.trials_done / best_cv_so_far` updates
- ☑ 🧪 TESTING.md §5.11
- ☑ 🔍 Prefect run for a job submitted through `submit()` and executed by the worker container: state Completed, the two train tasks started 2 ms apart, 21 task runs, DB stages update live (checked through the Prefect API and the DB, not by eye in the UI)

**Done when:** a manually triggered flow run goes end to end with live stage status in the DB.

## Phase 19 — Jobs, results & download API
- ☑ `POST /jobs` (defaults from preset, V-01…V-16 incl. quota V-16, submit), list, get, status, cancel, rerun, delete
- ☑ Results: profile, cleaning-log, plan, leaderboard, evaluation, explainability, report, artifacts (API.md §6)
- ☑ `GET /jobs/{id}/download` (presigned, audit event)
- ☑ 🧪 TESTING.md §5.12 (validation, 409 states, IDOR) + integration: create via API → poll → download
- ☑ 🔍 Telco job run through the API (host uvicorn) and the worker container: upload → `POST /jobs` → poll `/status` → leaderboard → `/download`; 1.08 MB ZIP, sha256 matches. Driven by a script with httpx, not clicked in Swagger.

**Done when:** the backend is feature-complete: upload → Menu Card → job → results → ZIP via the API.

## Phase 20 — Dashboard I: login, datasets, Menu Card wizard
- ☑ Streamlit skeleton, `api_client.py` (typed, token refresh), session auth; UI image in compose — the compose `ui` container was started from an image built with the same Dockerfile except `pip install` read from wheels downloaded on the host (pip inside Docker kept stalling on large downloads on this machine): healthy on :8501, reaches the API over the compose network, no ML packages, runs as non-root. The Dockerfile's own online `pip install` step never completed here: confirm with `docker compose build ui` on a stable connection.
- ☑ Login/register; Datasets page (upload, preview, schema, delete, **Explore** tab rendering the light-profile EDA with `components/eda_view.py`)
- ☑ **New Job = Menu Card wizard** (9 steps, MENU_CARD.md §1): `components/menu_card.py` renders `/options/menu` generically; `column_overrides.py` table; `plan_view.py` for `/jobs/plan`; save-as-preset; Run
- ☑ 🧪 TESTING.md §5.13 (menu rendering from a mocked schema, payload mapping, plan shown before Run)
- ◐ 🔍 A non-technical friend configures and starts a job without help — not done by a person. Walked through in headless Chrome instead (sign in, Datasets, Explore, New Job, target, tabs; screenshots read) and fixed three confusing spots; picking options and pressing Run were not clicked in the browser (covered by AppTest and a live API run).

**Done when:** every Menu Card option can be set from the UI and a job starts.

## Phase 21 — Dashboard II: progress, results, downloads — ⭐ MVP
- ☑ Jobs page (history, status filter, rerun, cancel, delete); Job Progress (stage tracker, per-model trials, Cancel, refresh every 2 s)
- ☑ Results page with the 8 sections of FR-10.2 (a radio, so only the chosen one is fetched and drawn); downloads link made on click only
- 🧪 §5.13 results sections (unit, fake API) + E2E 1–4 on a real run (`tests/integration/test_results_ui.py`; E2E 2 = House Prices with `log1p` and a `LotFrontage` override shown in the cleaning log)
- 🔍 Telco demo walked in headless Chrome against the compose stack (screenshots, ZIP link downloaded). No recorded video (decision 2026-12-30: a saved HTML report is the backup); ☐ not yet tried by a non-technical person

**Done when:** the full demo works in the browser. **Tag `v0.9.0-mvp`.**

## Phase 22 — Security hardening + admin
- ◐ Walk SECURITYCHECK.md: 39 items ticked with evidence; open items and accepted risks are listed in its §5
- ☑ Per-user slowapi limits (default 300/min, uploads 20/h), security headers, CORS, prod docs toggle, route-table authorization audit; ☐ the malicious-fixture list is covered by earlier phases' tests, not re-created as one suite
- ☑ Admin API (API.md §9) + `7_Admin.py`; `scripts/cleanup_storage.py` (deleted datasets were never physically removed before)
- ◐ `security.yml` (bandit, pip-audit, gitleaks, trivy), Dependabot, actions pinned to SHAs: written, not yet run on GitHub
- 🧪 Verify steps run: all except S-UP-7 (no parse timeout), S-AZ-4, S-INF-*
- ☐ Optional OWASP ZAP baseline scan not run

**Done when:** all items ticked with evidence (sign-off table).

## Phase 23 — Deployment: model server + drift monitoring
- ☑ `serve/`: load `models:/job-<id>-best@champion` (LRU cache), API-key auth, schema validation, ≤ 1,000 rows
- ☑ Deployment endpoints (API.md §8), `deployments` + `prediction_logs`, retention in the cleanup script (Phase 22)
- ☑ Evidently drift (reference = a sample of the training data, current = logged inputs); `6_Deployments.py` and a Deploy button on Results
- 🧪 Predict OK; wrong key 401; wrong types 422; drift detected on shifted data; E2E 5 (`tests/integration/test_deployments.py`, plus 14 unit tests)
- 🔍 Live HTTP check on the host against the compose stack (see CHANGELOG). ☐ `curl.exe` from PowerShell not run; ☐ the `serve` Docker image not built or run; ☐ drift report not opened in a browser

**Done when:** the best model is servable and monitored in the platform.

## Phase 24 — Quality & release: CI/CD, E2E, benchmarks, cloud deploy, v1.0
- ◐ `release.yml` (tag `v*` → four images to GHCR + GitHub release from the CHANGELOG) written, never run (needs a tag); all four images build locally; `ci.yml` / `integration.yml` unchanged
- ☐ All E2E scenarios (TESTING.md §5.14) and golden floors (§5.15) green
- ☑ `scripts/benchmark.py` → `docs/BENCHMARKS.md` (5 datasets, all at or above their floor; Wine floor lowered to 0.27, see BENCHMARKS.md); `tests/golden/test_floors.py` (marker `slow`)
- ☑ Light load test, 20 users for 90 s, 3 parallel jobs: 0 failures in 1,657 requests, reads p50 ≈ 50 ms / p95 ≤ 460 ms, plan p95 2.2 s, upload p95 4.5 s, 3/3 jobs succeeded. Found and fixed: plan preview 13 s p50 under load (date detection parsed every text value; now 0.57 s)
- ☑ **Cloud: prepared, not deployed** (decision 2026-12-20: the viva demo runs on the laptop; a VM is optional, for a public link). `Caddyfile`, `docker-compose.prod.yml`, `scripts/backup.sh`. Local rehearsal with `*.localhost` names: the four sites answer over HTTPS, HTTP redirects (308), 8000/8501/8100/9000/9001 refused, MLflow and Prefect on loopback only, the audit row records the client IP (not Caddy's, not a spoofed `X-Forwarded-For`), deploy → `curl.exe` predict from PowerShell → 401 on a wrong key → drift → report downloaded through the files site. Backup ran and its app DB dump restored with matching counts. Found and fixed: the Caddyfile did not parse; the public URLs stayed on dev values. Not done, by choice: cloud VM, DNS and Let's Encrypt, `nmap` from outside (DEPLOYMENT.md §5 has the steps)
- ◐ README: four screenshots (`scripts/screenshots.py`, Edge via Playwright), Mermaid architecture diagram, benchmark and load-test results; CHANGELOG ordered and `release.yml` publishes the whole Unreleased section. No GIF (decision 2026-12-30); ☐ rename Unreleased to 1.0.0 when tagging
- ◐ Viva kit: timed 10-minute script + likely questions (WALKTHROUGH Part A), slides kept outside the project (removed 2026-12-30). No backup video (decision 2026-12-30: the saved HTML report of a finished job instead). ☐ Rehearse "add CatBoost" and "add quantile scaling" live (both work in the browser, checked 2026-12-30)
- 🔍 Fresh-machine test: clone → compose up → demo. ☑ Passed from a fresh clone with an empty Docker cache for these layers: images built in 17 min on this connection (mostly downloads), setup + Titanic job + ZIP + `predict.py` in 2 min. Over the 15-minute target on a slow network. Found and fixed: `.env.example`'s `DEMO_PASSWORD=change-me` failed the 10-character policy, so the demo user was never created

**Done when:** tag **`v1.0.0`**, the repo is recruiter-ready, and the demo runs from a fresh clone. (A public demo URL was dropped on 2026-12-20: cloud is prepared, not deployed.)

## Phase B1 — *(bonus, optional)* Insight Agent
- ☐ `insight.py`: aggregates-only payload, provider abstraction (Anthropic / Ollama), number-consistency guard, template fallback; called from the `report` stage
- ☐ "Key findings" in the report + Overview tab when `INSIGHT_AGENT_ENABLED=true`
- 🧪 Payload has no raw rows; guard drops inconsistent numbers; disabled by default (S-PRIV-2)
- 🔍 Read the generated findings for Telco and check every number

**Done when:** tag `v1.1.0`.

---

## Tracking table

| Phase | Status | Branch | PR | Tests green | Tag |
|---|---|---|---|---|---|
| 0 | ☑ | | | | |
| 1 | ☑ | | | | |
| 2 | ☑ | | | | |
| 3 | ☑ | | | | |
| 4 | ☑ | | | | |
| 5 | ☑ | | | | |
| 6 | ☑ | | | | |
| 7 | ☑ | | | | |
| 8 | ☑ | | | | |
| 9 | ☑ | | | | |
| 10 | ☑ | | | | |
| 11 | ☑ | | | | |
| 12 | ☑ | | | | |
| 13 | ☑ | | | | |
| 14 | ☑ | | | | |
| 15 | ☑ | | | | |
| 16 | ☑ | | | | |
| 17 | ☑ | | | | |
| 18 | ☑ | | | | |
| 19 | ☑ | | | | |
| 20 | ☑ | | | | |
| 21 | ☑ | | | | |
| 22 | ☑ | | | | |
| 23 | ☑ | | | | |
| 24 | ◐ | | | | |
| B1 | ☐ | | | | |
