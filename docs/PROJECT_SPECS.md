# Project Specifications — AutoML Forge

Version: 1.1 (design) · Status: Approved for build
Related: [MENU_CARD.md](MENU_CARD.md) · [FEATURES.md](FEATURES.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [TODO.md](TODO.md)

---

## 1. Vision

Make building a trustworthy, explainable ML model on tabular data as easy as filling in a **menu card**, while showing exactly what was done to the data. The outputs should be reusable outside the platform.

## 2. Objectives

| # | Objective | Measured by |
|---|---|---|
| O1 | Automate the full tabular ML workflow end to end | A job goes from upload to ZIP with zero code written by the user |
| O2 | Give the user control | Every processing step, algorithm, metric and output option is selectable in the Menu Card, with "Auto" defaults |
| O3 | Be transparent | 100% of data changes appear in the audit log with `decided_by` (user/auto/system) and a reason |
| O4 | Be correct | No data leakage, verified by the leakage test suite (TESTING.md §5.4) |
| O5 | Be extensible | A new algorithm or processing option is added with one file and no UI change |
| O6 | Be production-grade | Containerised, orchestrated, tested (≥ 80% coverage), CI-gated, secured |
| O7 | Be reproducible | Re-running a job's `config.yaml` on the same file and library versions gives the same leaderboard. Exception: tuning that runs into its time budget, where a faster machine tries more settings (BENCHMARKS.md) |

## 3. Scope

### 3.1 In scope (v1.0)
- Tabular datasets: CSV, XLSX, Parquet.
- Tasks: binary classification, multiclass classification, regression.
- **Menu Card:** user-selectable cleaning, preprocessing, column overrides, algorithms, tuning, metric, explainability and output options, plus presets and saved presets (MENU_CARD.md).
- Automated stages (profile includes full EDA): load → profile → clean → split → preprocess → train → compare → explain → report → package.
- Live job progress, cancellation, job history, rerun.
- Dashboard with all results; downloadable ZIP.
- Multi-user with authentication; users see only their own data.
- One-click deployment of the best model + drift monitoring (Phase 23, optional item 14 of the project brief).

### 3.2 Out of scope (v1.0) → future work
- Images, audio, free-text NLP, time-series forecasting.
- Deep-learning AutoML / neural architecture search.
- Distributed training (Kubernetes, Spark, Ray clusters).
- User-supplied Python code or custom formulas (security, ADR-009).
- Streaming data.
- ONNX export (ADR-011).

## 4. Users & personas

| Persona | Needs |
|---|---|
| **Analyst / student (primary)** | Upload data, choose options from a menu, get a good model and understand why it works |
| **ML engineer** | Control over preprocessing, a fast strong baseline, reproducible artifacts, an inference kit |
| **Evaluator / examiner** | Evidence of correctness, explainability and engineering quality |
| **Admin** | Manage users, see system health and storage |

## 5. Functional requirements

### FR-1 Authentication & authorization
- FR-1.1 Register with email + password (10 chars to 72 bytes, not in the common-password list); bcrypt hashing.
- FR-1.2 Login → JWT access token (15 min) + refresh token (7 days, rotated on use).
- FR-1.3 5 failed logins → account locked for 15 min.
- FR-1.4 Every dataset, job, preset and deployment belongs to one user. Cross-user access returns 404.
- FR-1.5 Role `admin` can list/deactivate users and view all jobs and stats.

### FR-2 Dataset management
- FR-2.1 Upload CSV/XLSX/Parquet ≤ `MAX_UPLOAD_MB` (200 MB), ≤ 1,000,000 rows, ≤ 500 columns.
- FR-2.2 Validate extension + magic bytes; detect encoding (UTF-8, else cp1252 as the legacy Western fallback) and delimiter.
- FR-2.3 Store raw file + Parquet copy in MinIO; metadata + schema in PostgreSQL.
- FR-2.4 Compute a **light profile** on ≤ 100,000 sampled rows at upload. Store it in `datasets.profile_summary` for the Menu Card.
- FR-2.5 Preview (first 100 rows, max 500), list, view, delete (soft delete, then storage cleanup).
- FR-2.6 **Explore** view per dataset: a quick EDA from the light profile (overview, univariate, missing values), available right after upload, before any job.

### FR-3 Menu Card (job configuration)
- FR-3.1 Served by the backend (`GET /options/menu`), built from the algorithm, metric and processing-option registries plus the light profile. The UI hard-codes nothing.
- FR-3.2 Sections:
  - dataset & target
  - preset
  - cleaning
  - preprocessing
  - column overrides
  - algorithms
  - tuning & budget
  - evaluation
  - EDA & explainability
  - output

  Every option, default, auto rule and range is defined in MENU_CARD.md §4–§12.
- FR-3.3 Presets `quick`, `balanced` (default), `thorough`. Users can save their own presets (FR-3.7).
- FR-3.4 Precedence: column override > explicit global choice > auto rule (MENU_CARD.md §2).
- FR-3.5 Plan preview (`POST /jobs/plan`): per-column steps with `decided_by` and reasons, per-algorithm pipeline, warnings, errors. No compute jobs started.
- FR-3.6 Validation rules V-01…V-16 and warnings W-01…W-07 (MENU_CARD.md §13), enforced server-side on plan and job creation.
- FR-3.7 Save / list / delete personal presets (`menu_presets` table).
- FR-3.8 The submitted configuration is stored immutably in `jobs.config`. The final decisions are stored in `jobs.resolved_plan`.

### FR-4 Profiling & EDA (stage `profile`)
- FR-4.1 Per column: inferred type (constant, boolean, datetime, id_like, text, numeric, categorical; rules in AGENTS.md §3), missing %, unique count, unique ratio.
- FR-4.2 Numeric: mean, std, min, max, quartiles, skew, kurtosis, IQR outlier %, histogram.
- FR-4.3 Categorical: top-10 frequencies, rare-category count (< 1%).
- FR-4.4 Dataset: rows, columns, duplicate rows, memory. Correlations: Pearson + Spearman (numeric) and Cramér's V (categorical), top 30 columns.
- FR-4.5 Target analysis: class balance + imbalance ratio (classification) or distribution + skew (regression).
- FR-4.6 Informational warnings (AGENTS.md §3). They take no actions.
- FR-4.7 `profile.json`, `eda.json` (statistics + Plotly figure specs) and the HTML EDA report.
- FR-4.8 Missing-value analysis: per-column bar, missingness matrix, co-missing correlation.
- FR-4.9 Feature-vs-target analysis with statistical tests (AGENTS.md §3, EDA part 5), controlled by `eda.bivariate`.
- FR-4.10 Mutual-information association ranking; multicollinearity pairs (|r| > 0.9).
- FR-4.11 Rule-based key insights, each citing its statistic.
- FR-4.12 EDA is descriptive only. No automatic decision uses whole-dataset target statistics (ADR-021).

### FR-5 Cleaning (stage `clean`, pre-split, stateless)
- FR-5.1 Actions and order as in AGENTS.md §4, each controlled by its Menu Card toggle (MENU_CARD.md §5). Dropping rows with a missing target and dropping free-text columns are mandatory.
- FR-5.2 Column `type` overrides applied first; overridden columns are never dropped by rules.
- FR-5.3 Every action is audited (stage, action, column, decided_by, reason, params, rows affected).
- FR-5.4 Output: cleaned dataset (Parquet + formula-escaped CSV).

### FR-6 Split & preprocessing (stages `split`, `preprocess`)
- FR-6.1 Hold-out split per `evaluation.test_size`, stratified for classification, seeded.
- FR-6.2 Leakage-suspect detection on training rows only; action per `cleaning.leakage_suspects`.
- FR-6.3 Plan resolution on training-split statistics with the shared plan resolver. Result stored in `jobs.resolved_plan` and audited.
- FR-6.4 One unfitted pipeline per algorithm, in the order of MENU_CARD.md §6. **All stateful steps are fitted only on training data / CV training folds.**

### FR-7 Training & tuning (stage `train`)
- FR-7.1 Stratified (classification) or shuffled K-fold (regression) CV with `evaluation.cv_folds`.
- FR-7.2 `tuning.mode = optuna`: TPE + median pruning within the per-algorithm time share (ARCHITECTURE.md §10) and `max_trials_per_algorithm`. `defaults_only`: one trial.
- FR-7.3 Up to `MAX_PARALLEL_TRAINERS` (default 2) algorithms train concurrently.
- FR-7.4 Refit the best params on the full training split; evaluate once on the test split with all task metrics.
- FR-7.5 Every trial and final model is logged to MLflow.
- FR-7.6 Algorithms with `max_train_rows` (svm, knn: 20,000) train on a stratified sample (W-03).
- FR-7.7 One algorithm failing does not fail the job (`partial_success`).

### FR-8 Comparison (stage `compare`)
- FR-8.1 Leaderboard columns:
  - rank, algorithm
  - CV mean ± std on the chosen metric, test score
  - all task metrics
  - fit time, inference ms per 1k rows, model size, trials
- FR-8.2 Direction-aware ranking; tie-breakers: lower CV std, then faster inference. Dummy baseline shown.
- FR-8.3 Plots: classification (confusion matrix, ROC, PR, calibration); regression (predicted vs actual, residual histogram, residuals vs predicted).
- FR-8.4 Warnings: overfit (CV–test gap > 0.10), weak signal (≤ baseline + 0.02).
- FR-8.5 Best model registered in MLflow as `job-<id>-best` with alias `champion`.

### FR-9 Explainability (stage `explain`)
- FR-9.1 SHAP global bar + beeswarm for the models in `explainability.scope`.
- FR-9.2 Dependence plots for the top 3 features.
- FR-9.3 `explainability.local_samples` waterfall explanations (0–20, default 5).
- FR-9.4 Explainer by plugin kind (TREE/LINEAR/KERNEL); permutation-importance fallback after 120 s.
- FR-9.5 Stage skipped if `explainability.enabled = false`.

### FR-10 Dashboard
- FR-10.1 Pages (STRUCTURE.md `ui/`):
  - Login / Register
  - Datasets
  - New Job (Menu Card wizard)
  - Jobs (history)
  - Job Progress
  - Results
  - Deployments
  - Admin
- FR-10.2 Results tabs:
  - Overview
  - EDA
  - Cleaning Log
  - Plan & Pipelines
  - Leaderboard
  - Evaluation
  - Explainability
  - Downloads
- FR-10.3 Progress page polls status every 2 s and offers Cancel.

### FR-11 Reporting & export (stages `report`, `package`)
- FR-11.1 Report in the formats chosen in `output.report_formats`. It includes the Menu Card choices and resolved plan.
- FR-11.2 One-click ZIP with the layout of ARCHITECTURE.md §7, shaped by the `output.*` options.
- FR-11.3 The ZIP passes a self-test before upload. It is downloaded via a presigned URL valid for 10 minutes, and its SHA-256 is shown.

### FR-12 Deployment & monitoring (Phase 23)
- FR-12.1 Deploy the best model (`models:/job-<id>-best@champion`) to the model server; an API key is shown once.
- FR-12.2 `POST /v1/predict/{deployment_id}`: up to 1,000 rows per request, schema-validated against `feature_schema.json`.
- FR-12.3 Prediction logs are kept 30 days. Evidently drift report: reference = training sample, current = logged inputs.

## 6. Non-functional requirements

| ID | Category | Requirement |
|---|---|---|
| NFR-1 | Performance | 50k rows × 30 cols, 4 algorithms, 10-min budget completes in ≤ 12 min on 4 vCPU / 8 GB |
| NFR-2 | Performance | API p95 < 300 ms for non-job endpoints (except upload and plan, < 5 s for 100k rows); predict p95 < 100 ms for 1 row |
| NFR-3 | Reliability | I/O task retries (2×); a job interrupted by a worker crash is marked `failed` and can be rerun |
| NFR-4 | Scalability | Horizontal workers (`--scale worker=N`); storage on S3-compatible backends |
| NFR-5 | Security | OWASP Top 10 mitigations; SECURITYCHECK.md checklist complete |
| NFR-6 | Reproducibility | Fixed seeds; config + library versions captured in the ZIP (O7) |
| NFR-7 | Observability | JSON logs with request/job IDs; Prefect UI; MLflow UI; `/health` & `/ready` |
| NFR-8 | Maintainability | ruff + mypy clean (strict on `core/`); coverage targets in TESTING.md §2; ADRs |
| NFR-9 | Portability | One `docker compose up` on Windows / macOS / Linux |
| NFR-10 | Usability | First-time user completes a job with the `balanced` preset in < 5 min without docs |

## 7. Constraints & assumptions
- Development on Windows 11 + Docker Desktop (WSL2) + VS Code + PowerShell.
- Demo machine: 8 GB RAM minimum for Docker (16 GB host recommended).
- No paid services required. The LLM Insight Agent is optional and off by default.
- A dataset must fit in one worker's memory (enforced by row/column limits).

## 8. Success criteria (project evaluation)
1. Live demo: upload Telco Churn → Menu Card with one column override → plan preview → results → ZIP → run `predict.py` from the ZIP in a fresh environment.
2. Leakage test suite passes in CI.
3. During the viva, add **CatBoost** as a new algorithm plugin and a new scaling option (e.g. `quantile`) in < 5 minutes each. Both appear in the Menu Card after a restart.
4. Coverage ≥ 80% overall (≥ 90% on `core/`), CI green.
5. Benchmarks on the 5 datasets below documented in `docs/BENCHMARKS.md` (generated in Phase 24).

## 9. Demo & benchmark datasets

| Dataset | Task | Rows | Purpose |
|---|---|---|---|
| Titanic | binary | 891 | Missing values, mixed types |
| Telco Customer Churn | binary | 7,043 | Numeric-as-text, ID column, imbalance (ratio 0.36) |
| Wine Quality | multiclass | 6,497 | Multiclass metrics |
| House Prices (Ames) | regression | 1,460 | Many features, skewed target (`log1p` demo) |
| Adult Income | binary | 48,842 | Scale, high-cardinality categoricals |

Titanic, Telco and House Prices are the three **demo datasets** shipped in `sample_data/`. All five are downloaded by `scripts/download_datasets.py`.
