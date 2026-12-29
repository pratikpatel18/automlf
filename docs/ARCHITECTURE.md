# Architecture — AutoML Forge

Related: [MENU_CARD.md](MENU_CARD.md) (all user options) · [AGENTS.md](AGENTS.md) (stage logic) · [DATABASE.md](DATABASE.md) · [API.md](API.md) · [DECISIONS.md](DECISIONS.md)

---

## 1. High-level view

```
                         ┌──────────────────────────┐
   Browser ────────────► │  Streamlit Dashboard     │  :8501
                         │  (ui/) Menu Card wizard  │
                         └────────────┬─────────────┘
                                      │ HTTP/JSON + JWT
                         ┌────────────▼─────────────┐
                         │  FastAPI Backend (api/)  │  :8000
                         │  auth · datasets · menu  │
                         │  jobs · results · export │
                         └──┬─────────┬─────────┬───┘
            SQLAlchemy      │         │ Prefect │ boto3 (S3 API)
         ┌──────────────────▼──┐  ┌───▼───────┐ │ ┌─────────────────┐
         │ PostgreSQL 16       │  │ Prefect   │ └►│ MinIO           │ :9000 / :9001
         │ automl · prefect ·  │◄─┤ Server    │   │ datasets        │
         │ mlflow databases    │  │ :4200     │   │ artifacts       │
         └──────────▲──────────┘  └───┬───────┘   │ exports · mlflow│
                    │                 │ work pool └────────▲────────┘
                    │         ┌───────▼──────────────┐     │
                    └─────────┤ Prefect Worker(s)    ├─────┘
                              │ runs automl_flow     │
                              │ (core/ ML engine)    ├──────┐
                              └──────────────────────┘      │ MLflow client
                                                     ┌──────▼──────────┐
                                                     │ MLflow Server   │ :5000
                                                     │ tracking+registry│
                                                     └────────▲────────┘
                              ┌──────────────────────┐        │
                              │ Model Server (serve/)├────────┘  :8100  (Phase 23)
                              │ /v1/predict, drift   │
                              └──────────────────────┘
```

**Key idea:** the API never does heavy ML work. It validates, stores and *submits* jobs. A Prefect worker runs the pipeline and writes:
- status → PostgreSQL
- files → MinIO
- experiments → MLflow

The UI talks only to the API.

The only light computation in the API:
- the light profile at upload (on a sample of ≤ 100,000 rows)
- the plan preview (`POST /jobs/plan`): the real cleaning, split and preprocessing plan, on at most 50,000 rows

## 2. Containers (docker-compose services)

Only the dashboard and the model server are open to the network. The other ports answer on this computer only (`127.0.0.1`): MLflow and Prefect have no login.

| Service | Image / build | Port (host) | Responsibility |
|---|---|---|---|
| `postgres` | postgres:16-alpine | internal 5432 | Databases `automl`, `prefect`, `mlflow` |
| `minio` | chainguard/minio | 127.0.0.1: 9000 (S3 API), 9001 (console) | Object storage |
| `minio-init` | build `docker/minio` (Alpine + `mc`) | – | Creates buckets + app user/policy, then exits |
| `mlflow` | build `docker/mlflow` | 127.0.0.1:5000 | Tracking server + model registry |
| `prefect-server` | prefecthq/prefect:3-python3.11 | 127.0.0.1:4200 | Orchestration API + UI |
| `api` | build `docker/api` | 127.0.0.1:8000 | FastAPI app |
| `cleanup` | build `docker/api` | – | `scripts/cleanup_storage.py` at every start, then once a day (DATABASE.md §6) |
| `worker` | build `docker/worker` | – | Prefect worker executing `automl_flow` (`--scale worker=N`) |
| `ui` | build `docker/ui` | 8501 | Streamlit dashboard |
| `serve` | build `docker/serve` | 8100 | Model serving + drift. Compose profile `serving` (Phase 23) |
| `caddy` | caddy:2 | 80, 443 | Prod only (`docker-compose.prod.yml`): HTTPS reverse proxy |

All app images install the same Python package `automl_forge`, so pipeline code is identical everywhere.

## 3. Layered code architecture

```
automl_forge/
├── api/            HTTP layer: routers, schemas, deps (no ML logic)
├── services/       Use cases: create job, plan preview, results, downloads
├── orchestration/  Prefect flow & tasks (thin wrappers over core/)
├── core/           Pure ML engine (no web, no DB):
│                   agents, EDA engine, processing-option registry, algorithm registry,
│                   metrics, planning (plan resolver), menu schema, tuning, plots
├── db/             SQLAlchemy models + repositories
├── storage/        S3/MinIO wrapper
├── tracking/       MLflow wrapper
├── serve/          Model server (Phase 23)
├── ui/             Streamlit app
└── common/         Config, logging, enums, errors, utils
```

**Dependency rule:**
- `api → services → (db, storage, orchestration, core.planning, core.menu)`
- `orchestration → core, db, storage, tracking`
- **`core` imports nothing else from the project.** It is unit-testable with plain DataFrames, and `scripts/run_local_pipeline.py` can chain the agents without Prefect (used in Phases 7–17, ADR-019).

## 4. Pipeline (the Prefect flow, Phase 18)

The 10 stages below are the canonical stage names, used by `job_stages.stage`, the status API and the UI tracker.

```
automl_flow(job_id)
 │  ctx = JobContext(config, seed, workdir, logger, cancel_check)
 ├─ 1  load        IngestionAgent    → DataFrame (exclusions, sampling, downcast)
 ├─ 2  profile     ProfilerAgent     → profile.json + EDA (eda.json, eda_report.html)
 ├─ 3  clean       CleanerAgent      → cleaned.parquet/.csv, audit entries
 ├─ 4  split       SplitterAgent     → split_indices.json, leakage suspects
 ├─ 5  preprocess  PreprocessorAgent → resolved_plan + pipeline factory
 ├─ 6  train       TrainerAgent × N  (concurrent .map, Optuna, MLflow)
 ├─ 7  compare     EvaluatorAgent    → leaderboard, plots, registry alias
 ├─ 8  explain     ExplainerAgent    → SHAP plots + values (or skipped)
 ├─ 9  report      ReporterAgent     → report.html / .pdf, model_card.md (+ InsightAgent if enabled)
 └─ 10 package     PackagerAgent     → automl_run_<job_id>.zip (+ self-test)
 finalize (not a stage): job status, best model, durations
```

- **Retries:** `retries=2, retry_delay_seconds=[10, 30]` on I/O tasks (load, uploads). No retries on deterministic ML errors. MLflow logging is best effort: a failure is logged and training goes on.
- **Status:** each stage moves `pending → running → succeeded | failed | skipped` in `job_stages`.
- **Cancellation:** a queued job ends at once, and its Prefect run does nothing when a worker picks it up. For a running one the API sets `jobs.cancel_requested = true`; the flow checks it between stages and between Optuna trials.
- **Dead workers:** the flow holds a Postgres advisory lock on its job while it works, and Postgres frees the lock when that worker's connection dies. Whoever reads the jobs next (API, admin page, cleanup) can then take the lock of a `running` job, which proves nobody works on it, and marks it `failed` (or `cancelled`, if that was asked for).
- **Global timeout:** `budget_minutes × 1.5 + 10` minutes.
- **Outcomes:**
  - one or more trainers failed, at least one succeeded → `partial_success`
  - all trainers failed → `failed`; compare/explain/report/package are `skipped`
  - `explainability.enabled = false` → `explain` is `skipped`

## 5. Data flow & storage layout

### MinIO buckets: `datasets`, `artifacts`, `exports`, `mlflow`
```
datasets/<user_id>/<dataset_id>/raw.<csv|xlsx|parquet>
datasets/<user_id>/<dataset_id>/data.parquet
artifacts/<user_id>/<job_id>/profile/profile.json | eda.json | eda_report.html | plots/*.png
artifacts/<user_id>/<job_id>/cleaning/cleaned.parquet | cleaned.csv | audit_log.json
artifacts/<user_id>/<job_id>/split/split_indices.json
artifacts/<user_id>/<job_id>/plan/resolved_plan.json
artifacts/<user_id>/<job_id>/models/<algorithm_key>/pipeline.joblib | metrics.json
artifacts/<user_id>/<job_id>/evaluation/leaderboard.csv | plots/*.png | plots/*.json
artifacts/<user_id>/<job_id>/explain/<algorithm_key>/shap_values.npz | top_features.json | plots/*.png
artifacts/<user_id>/<job_id>/report/report.html | report.pdf | model_card.md | insights.md
exports/<user_id>/<job_id>/automl_run_<job_id>.zip
mlflow/…  (managed by MLflow)
```
Exports are kept until the job is deleted (DATABASE.md §6).

### PostgreSQL
Metadata only. Large data never goes into the DB (ADR-007).

## 6. Leakage-safe design (the most important correctness rule)

| Operation | Learns statistics from data? | Where it runs |
|---|---|---|
| Drop rows with missing target, drop duplicates, normalise missing tokens, type coercion, datetime → parts | No | Before split (CleanerAgent) |
| Drop constant / ID-like / high-missing / text columns | Structural properties only, never the target | Before split (CleanerAgent) |
| Leakage-suspect detection (uses the target) | Yes | After split, **training rows only** (SplitterAgent) |
| Imputation, missing indicators, outlier capping, skew transform, scaling, encoding (incl. target encoding), feature selection, PCA, SMOTE / undersampling, target transform | **Yes** | **Inside the model pipeline**, fitted per CV training fold and on the training split only |

The exported artifact is one `Pipeline(preprocessing → model)`, so inference applies exactly the same transformations (ADR-003).

## 7. Output ZIP layout

```
automl_run_<job_id>.zip
├── README.txt                     # contents, usage, trust warning for joblib files
├── config.yaml                    # full JobConfig, resolved plan summary, seed, library versions
├── notebook.ipynb                 # walk-through: data, leaderboard, scores, plots, retrain, predict; only with data/
├── data/                          # only if output.include_cleaned_data = true
│   ├── cleaned_dataset.csv        # formula-injection escaped
│   └── split_info.json
├── reports/
│   ├── final_report.pdf           # if "pdf" in output.report_formats
│   ├── final_report.html          # if "html" in output.report_formats
│   ├── eda_report.html            # if output.include_eda_report = true, and only with data/: it shows rows
│   ├── cleaning_audit_log.json
│   ├── resolved_plan.json
│   ├── leaderboard.csv
│   └── plots/*.png
├── model/
│   ├── best_pipeline.joblib
│   ├── all/<algorithm_key>.joblib # only if output.models = "all"
│   ├── feature_schema.json        # input columns, types, allowed categories, how to clean new rows
│   ├── metrics.json
│   └── model_card.md
└── inference/
    ├── predict.py                 # python predict.py --input new.csv --output preds.csv
    ├── app.py                     # minimal FastAPI server (POST /predict)
    ├── requirements.txt           # pinned versions used in training
    └── Dockerfile
```

## 8. Algorithm plugin registry

```python
# core/registry/base.py
class AlgorithmPlugin(ABC):
    key: str                        # "random_forest"
    display_name: str               # "Random Forest"
    task_types: set[TaskType]       # {BINARY, MULTICLASS, REGRESSION}
    speed: Literal["very fast", "fast", "medium", "slow"]
    interpretability: Literal["high", "medium", "low"]
    needs_scaling: bool             # drives "auto" scaling and outlier capping
    supports_class_weight: bool     # drives "auto" imbalance handling
    max_train_rows: int | None      # 20_000 for svm/knn, else None
    explainer: ExplainerKind        # TREE | LINEAR | KERNEL

    @abstractmethod
    def build(self, task: TaskType, params: dict, seed: int) -> BaseEstimator: ...
    @abstractmethod
    def default_params(self, task: TaskType) -> dict: ...
    @abstractmethod
    def search_space(self, trial: optuna.Trial, task: TaskType) -> dict: ...
```

- Plugins live in `core/registry/plugins/*.py`, self-register with `@register`, and are auto-discovered at startup (`pkgutil.iter_modules`).
- The 14 built-in plugins and their properties are listed in MENU_CARD.md §8.
- `GET /api/v1/algorithms?task_type=` and the menu schema read this registry, so the UI menu is always in sync.

## 9. Metric registry, processing-option registry, menu schema and plan resolver

**Metric registry** (`core/metrics.py`): each metric declares
- `key`, `display_name`, `task_types`
- `greater_is_better`, `needs_proba`
- `fn`
- `is_default_for`

Lists and defaults: MENU_CARD.md §10.

**Processing-option registry** (`core/processing/`): each option declares
- `step`, `value`, `label`, `help`
- `applies_to` (numeric / categorical / boolean / all), `task_types`
- `build(params, seed)` → sklearn/imblearn transformer

Steps:
- `numeric_imputation`, `categorical_imputation`
- `outliers`, `skew_transform`, `scaling`, `encoding`
- `feature_selection`, `imbalance`, `target_transform`

**Menu schema builder** (`core/menu.py`): combines the three registries with presets and the dataset's light profile. The output (sections, fields, choices, defaults, recommendations, disabled reasons) is served by `GET /options/menu` (MENU_CARD.md §15).

**Plan resolver** (`core/planning.py`): `resolve_plan(stats, options, overrides, task_type, plugins) -> ResolvedPlan`. It applies the precedence *column override > explicit global choice > auto rule* (MENU_CARD.md §2) to the statistics of the training split. Preview and real run share one implementation (`core/agents/preprocessor.py`):
1. `POST /jobs/plan` (`core/jobplan.py`), on at most 50,000 rows; it also checks the validation rules V-01…V-15
2. the `preprocess` stage, on all rows

## 10. Time-budget manager (`core/tuning.py`)

```
total = tuning.budget_minutes × 60
reserve 15% for compare, explain, report, package
train_budget = total × 0.85
per_algorithm_timeout = train_budget × min(MAX_PARALLEL_TRAINERS, n_algorithms) / n_algorithms
Optuna: study.optimize(timeout=per_algorithm_timeout, n_trials=max_trials_per_algorithm)
TPESampler(seed) + MedianPruner(n_warmup_steps=2) on fold-level scores
trial 0 = plugin default params (always runs, even if over budget)
mode = defaults_only → exactly 1 trial per algorithm
```

## 11. Progress & status

- Each stage writes to `job_stages`. Trainers update `model_runs.trials_done` and `best_cv_so_far` after every trial.
- `GET /jobs/{id}/status` returns stages + per-model progress. The UI polls it every 2 s (ADR-010).

## 12. Cross-cutting concerns

| Concern | Approach |
|---|---|
| Config | `pydantic-settings` reading `.env` (DEPLOYMENT.md §2) |
| Logging | `structlog` JSON; `request_id` (API middleware) and `job_id` (tasks) bound; secret redaction |
| Errors | Domain exceptions → RFC 7807 problem+json |
| Seeds | `data.seed` → numpy, random, model `random_state`, Optuna sampler, splitters, SMOTE |
| Versions | Library versions captured into `config.yaml` and `inference/requirements.txt` |
| Health | `/api/v1/health` (process) and `/api/v1/ready` (DB, MinIO, Prefect, MLflow) |
| MLflow naming | experiment `job-<job_id>`; registered model `job-<job_id>-best`; alias `champion`; URI `models:/job-<job_id>-best@champion` |

## 13. Technology inventory

| Library / tool | Version (pin family) | Used for | First phase |
|---|---|---|---|
| Python | 3.11 | everything | 0 |
| FastAPI, Uvicorn | 0.115.x / 0.32.x | REST API | 1 |
| Pydantic, pydantic-settings | 2.x | schemas, config, JobConfig validation | 2 |
| SQLAlchemy, Alembic, psycopg | 2.0.x / 1.14.x / 3.2.x | ORM, migrations, driver | 2 |
| boto3 | 1.35.x | S3/MinIO client | 2 |
| structlog | 24.x | structured logging | 2 |
| bcrypt, PyJWT | 4.x / 2.9.x | password hashing (direct; passlib is unmaintained and breaks on bcrypt ≥ 4.1), JWT | 3 |
| pandas, numpy, pyarrow | 2.x / 1.26.x / 17.x | data handling, Parquet | 4 |
| openpyxl, defusedxml | 3.1.x / 0.7.x | XLSX, safe XML | 4 |
| scipy | 1.14.x | statistics (skew, Cramér's V) | 5 |
| Jinja2, Plotly, matplotlib | 3.1.x / 5.x / 3.9.x | HTML templates, charts | 6 |
| scikit-learn | ≥ 1.5, < 1.6 | pipelines, transformers (incl. TargetEncoder), models, metrics | 8 |
| imbalanced-learn | 0.12.x | SMOTE, RandomUnderSampler, imblearn Pipeline | 8 |
| xgboost, lightgbm | 2.1.x / 4.6.x | boosted tree plugins | 9 |
| optuna | 4.x | hyperparameter tuning | 12 |
| mlflow | 2.17.x | tracking, model registry (aliases) | 13 |
| shap | 0.46.x | explainability | 15 |
| WeasyPrint | 70.x | HTML → PDF | 16 |
| prefect | 3.x | orchestration | 18 |
| streamlit | 1.40.x | dashboard | 20 |
| slowapi | 0.1.9 | rate limiting (auth first, all routes in Phase 22) | 3 |
| evidently | 0.4.x | drift reports | 23 |
| pytest, hypothesis, pytest-cov | latest stable | testing | 0 |
| ruff, mypy, bandit, pip-audit, gitleaks, trivy | latest stable | quality & security | 0 / 22 |
| anthropic SDK / Ollama (optional) | latest | Insight Agent | B1 |

Exact pins live in `requirements/*.txt`. They are upgraded through Dependabot PRs (ADR-015).

## 14. Optional extension: Insight Agent (bonus phase B1)

Off by default (`INSIGHT_AGENT_ENABLED=false`).

- **Input:** aggregates only (profile summary, audit log, leaderboard, top SHAP features), never raw rows.
- **Output:** a short "Key findings" section in the report and the Overview tab.
- **When it runs:** inside the `report` stage, so the stage list stays at 10.

Details: AGENTS.md §12.
