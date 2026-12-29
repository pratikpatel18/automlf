# Database — AutoML Forge

Related: [ARCHITECTURE.md](ARCHITECTURE.md) §5 · [API.md](API.md) · [MENU_CARD.md](MENU_CARD.md)

PostgreSQL 16 holds **metadata only**. Files live in MinIO; experiments live in MLflow (ADR-007). One Postgres instance hosts three databases:

| Database | DB user | Used by |
|---|---|---|
| `automl` | `automl_app` | API, worker (this document) |
| `prefect` | `prefect` | Prefect server |
| `mlflow` | `mlflow` | MLflow tracking server |

- ORM: SQLAlchemy 2.0 (typed `Mapped[]`).
- Migrations: Alembic.
- IDs: UUIDv4, except the log tables (`bigserial`).
- Timestamps: `timestamptz` (UTC).
- Emails: `citext` (extension created in `init.sql`).

---

## 1. Entity-relationship diagram

```
users 1──* datasets 1──* jobs 1──* job_stages
  │                       │ 1──* model_runs
  │                       │ 1──* cleaning_actions        (audit log of data decisions)
  │                       │ 1──* artifacts
  │                       │ 1──1 exports
  │                       └ 1──* deployments 1──* prediction_logs
  ├──* menu_presets
  ├──* refresh_tokens
  └──* audit_events                                       (security audit)
```

## 2. Tables

### 2.1 `users`
| Column | Type | Constraints / notes |
|---|---|---|
| id | uuid | PK |
| email | citext | UNIQUE, NOT NULL |
| password_hash | text | bcrypt, cost 12 |
| full_name | varchar(120) | |
| role | varchar(16) | CHECK in (`user`, `admin`), default `user` |
| is_active | boolean | default true |
| failed_login_count | int | default 0 |
| locked_until | timestamptz | NULL |
| created_at, updated_at | timestamptz | default now() |

### 2.2 `refresh_tokens`
| Column | Type | Notes |
|---|---|---|
| id | uuid | PK |
| user_id | uuid | FK users ON DELETE CASCADE |
| token_hash | char(64) | SHA-256; raw token never stored |
| expires_at | timestamptz | created + 7 days |
| revoked_at | timestamptz | NULL = active |
| created_at | timestamptz | |

### 2.3 `datasets`
| Column | Type | Notes |
|---|---|---|
| id | uuid | PK |
| owner_id | uuid | FK users ON DELETE CASCADE |
| name | varchar(200) | |
| original_filename | varchar(255) | sanitized, display only |
| file_format | varchar(10) | `csv` / `xlsx` / `parquet` |
| size_bytes | bigint | |
| sha256 | char(64) | |
| raw_key, parquet_key | text | MinIO keys (ARCHITECTURE.md §5) |
| n_rows, n_cols | int | |
| schema | jsonb | `[{"name","dtype","n_missing","n_unique"}]` |
| profile_summary | jsonb | light profile on ≤ 100,000 sampled rows: per-column detected type, missing %, skew, outlier %, n_unique; used by the Menu Card and the Explore tab |
| status | varchar(16) | `uploaded` / `ready` / `failed` / `deleted` |
| error | text | |
| created_at | timestamptz | |

Indexes: `(owner_id, created_at DESC)`, `(owner_id, sha256)` (non-unique; used for the duplicate-upload warning).

### 2.4 `menu_presets`
| Column | Type | Notes |
|---|---|---|
| id | uuid | PK |
| owner_id | uuid | FK users ON DELETE CASCADE |
| name | varchar(100) | UNIQUE per owner |
| config | jsonb | partial `JobConfig` (no `dataset_id`, `target`, `name`) |
| created_at, updated_at | timestamptz | |

Built-in presets (`quick`, `balanced`, `thorough`) are defined in code (`core/menu.py`), not in this table.

### 2.5 `jobs`
| Column | Type | Notes |
|---|---|---|
| id | uuid | PK |
| owner_id | uuid | FK users |
| dataset_id | uuid | FK datasets ON DELETE CASCADE |
| name | varchar(200) | |
| preset | varchar(100) | `quick` / `balanced` / `thorough` / `custom` / saved preset name |
| config | jsonb | immutable validated `JobConfig` (MENU_CARD.md §14), defaults filled in |
| resolved_plan | jsonb | final per-column decisions + per-algorithm pipelines, written by stage `preprocess` |
| task_type | varchar(16) | resolved: `binary` / `multiclass` / `regression` |
| target | varchar(255) | copy of `config.target` (for filtering) |
| metric | varchar(32) | copy of `config.evaluation.metric` |
| status | varchar(20) | see §3 |
| cancel_requested | boolean | default false |
| prefect_flow_run_id | uuid | |
| mlflow_experiment_id | varchar(64) | experiment `job-<id>` |
| best_model_run_id | uuid | FK model_runs, NULL |
| best_score | double precision | |
| warnings | jsonb | W-xx codes + evaluator/explainer warnings |
| error | text | |
| queued_at, started_at, finished_at | timestamptz | |
| duration_seconds | double precision | |

Indexes: `(owner_id, queued_at DESC)`, `(status)`, `(dataset_id)`.

### 2.6 `job_stages`
| Column | Type | Notes |
|---|---|---|
| id | bigserial | PK |
| job_id | uuid | FK jobs ON DELETE CASCADE |
| stage | varchar(16) | `load`, `profile`, `clean`, `split`, `preprocess`, `train`, `compare`, `explain`, `report`, `package` |
| order_index | smallint | 1–10 |
| status | varchar(16) | see §3 |
| progress | real | 0.0–1.0 |
| message | text | e.g. "2/4 algorithms done" |
| started_at, finished_at | timestamptz | |

UNIQUE `(job_id, stage)`. All 10 rows are inserted as `pending` when the job is created.

### 2.7 `model_runs`
| Column | Type | Notes |
|---|---|---|
| id | uuid | PK |
| job_id | uuid | FK jobs ON DELETE CASCADE |
| algorithm_key | varchar(64) | registry key (MENU_CARD.md §8) |
| status | varchar(16) | see §3 |
| sampled_rows | int | NULL unless `max_train_rows` applied |
| trials_done | int | default 0 |
| best_cv_so_far | double precision | live progress |
| best_params | jsonb | |
| cv_mean, cv_std | double precision | on the chosen metric |
| test_score | double precision | on the chosen metric |
| test_metrics | jsonb | all task metrics |
| fit_seconds | double precision | |
| inference_ms_per_1k | double precision | |
| model_size_bytes | bigint | |
| rank | smallint | 1 = best; NULL if failed |
| mlflow_run_id | varchar(64) | |
| model_key | text | MinIO key of `pipeline.joblib` |
| error | text | |
| started_at, finished_at | timestamptz | |

UNIQUE `(job_id, algorithm_key)`.

### 2.8 `cleaning_actions` (data-decision audit log)
| Column | Type | Notes |
|---|---|---|
| id | bigserial | PK |
| job_id | uuid | FK jobs ON DELETE CASCADE |
| seq | int | order within the job |
| stage | varchar(16) | `load`, `profile`, `clean`, `split`, `preprocess`, `train`, `explain` |
| action | varchar(48) | e.g. `drop_column`, `impute`, `encode_onehot`, `cap_outliers`, `sample_rows` |
| column_name | varchar(255) | NULL for row-level / global actions |
| decided_by | varchar(8) | `user` / `auto` / `system` |
| reason | text | |
| params | jsonb | |
| rows_affected | int | |
| created_at | timestamptz | |

Index: `(job_id, seq)`.

### 2.9 `artifacts`
| Column | Type | Notes |
|---|---|---|
| id | uuid | PK |
| job_id | uuid | FK jobs ON DELETE CASCADE |
| kind | varchar(32) | `profile_json`, `eda_json`, `eda_html`, `cleaned_csv`, `cleaned_parquet`, `resolved_plan`, `leaderboard`, `plot`, `shap`, `model`, `report_html`, `report_pdf`, `model_card`, `insights`, `audit_log`, `split_indices`, `other` |
| name | varchar(255) | |
| storage_key | text | |
| content_type | varchar(100) | |
| size_bytes | bigint | |
| sha256 | char(64) | |
| meta | jsonb | e.g. `{"algorithm_key": "lightgbm", "plot": "roc"}` |
| created_at | timestamptz | |

### 2.10 `exports`
| Column | Type | Notes |
|---|---|---|
| job_id | uuid | PK, FK jobs ON DELETE CASCADE |
| storage_key | text | |
| size_bytes | bigint | |
| sha256 | char(64) | shown to the user |
| self_test_passed | boolean | |
| download_count | int | default 0 |
| created_at | timestamptz | |

### 2.11 `deployments` (Phase 23)
| Column | Type | Notes |
|---|---|---|
| id | uuid | PK |
| owner_id | uuid | FK users |
| job_id | uuid | FK jobs |
| model_run_id | uuid | FK model_runs |
| mlflow_model_uri | text | `models:/job-<job_id>-best@champion` |
| api_key_hash | char(64) | SHA-256; key shown once |
| api_key_prefix | varchar(12) | e.g. `amf_3F9k` for display |
| status | varchar(16) | `active` / `paused` / `deleted` |
| request_count | bigint | default 0 |
| created_at | timestamptz | |

### 2.12 `prediction_logs` (Phase 23)
| Column | Type | Notes |
|---|---|---|
| id | bigserial | PK |
| deployment_id | uuid | FK deployments ON DELETE CASCADE |
| features | jsonb | input row (used for drift) |
| prediction | jsonb | label/value + probabilities |
| latency_ms | real | |
| created_at | timestamptz | |

Index: `(deployment_id, created_at)`.

### 2.13 `audit_events` (security audit)
| Column | Type | Notes |
|---|---|---|
| id | bigserial | PK |
| user_id | uuid | NULL for anonymous |
| event | varchar(48) | `login_success`, `login_failed`, `dataset_upload`, `dataset_delete`, `preset_save`, `job_create`, `job_cancel`, `job_delete`, `export_download`, `deploy_create`, `api_key_rotate`, `admin_user_update` |
| ip | inet | |
| user_agent | text | |
| details | jsonb | never contains secrets |
| created_at | timestamptz | |

## 3. Status state machines (`common/enums.py`)

```
jobs:        queued ─► running ─► succeeded | partial_success | failed | cancelled
             queued ─► cancelled
job_stages:  pending ─► running ─► succeeded | failed
             pending ─► skipped
model_runs:  pending ─► running ─► succeeded | failed | cancelled
```
Transitions are enforced in `JobRepository.transition()`; illegal ones raise `InvalidStateTransition`.

## 4. DDL excerpt (the real source is Alembic)

```sql
CREATE TABLE jobs (
  id uuid PRIMARY KEY,
  owner_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  dataset_id uuid NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
  name varchar(200) NOT NULL,
  preset varchar(100) NOT NULL DEFAULT 'balanced',
  config jsonb NOT NULL,
  resolved_plan jsonb,
  task_type varchar(16) NOT NULL CHECK (task_type IN ('binary','multiclass','regression')),
  target varchar(255) NOT NULL,
  metric varchar(32) NOT NULL,
  status varchar(20) NOT NULL DEFAULT 'queued'
    CHECK (status IN ('queued','running','succeeded','partial_success','failed','cancelled')),
  cancel_requested boolean NOT NULL DEFAULT false,
  prefect_flow_run_id uuid,
  mlflow_experiment_id varchar(64),
  best_model_run_id uuid,
  best_score double precision,
  warnings jsonb NOT NULL DEFAULT '[]',
  error text,
  queued_at timestamptz NOT NULL DEFAULT now(),
  started_at timestamptz,
  finished_at timestamptz,
  duration_seconds double precision
);
CREATE INDEX ix_jobs_owner_queued ON jobs (owner_id, queued_at DESC);
CREATE INDEX ix_jobs_status ON jobs (status);

CREATE TABLE cleaning_actions (
  id bigserial PRIMARY KEY,
  job_id uuid NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
  seq int NOT NULL,
  stage varchar(16) NOT NULL,
  action varchar(48) NOT NULL,
  column_name varchar(255),
  decided_by varchar(8) NOT NULL CHECK (decided_by IN ('user','auto','system')),
  reason text NOT NULL,
  params jsonb NOT NULL DEFAULT '{}',
  rows_affected int,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ix_cleaning_actions_job_seq ON cleaning_actions (job_id, seq);
```

## 5. Migrations workflow

```powershell
docker compose exec api alembic revision --autogenerate -m "add menu_presets"
# review the generated file in alembic/versions/ before applying!
docker compose exec api alembic upgrade head
docker compose exec api alembic downgrade -1
```
Rules:
- Never edit an applied migration.
- Every migration has a working `downgrade()`.
- CI runs `upgrade head → downgrade base → upgrade head` (TESTING.md §6).

## 6. Data retention & cleanup (`scripts/cleanup_storage.py`)

The compose service `cleanup` runs the script at every start and then once a day.

| Data | Retention |
|---|---|
| Datasets, jobs, artifacts, exports (ZIP) | Until the user deletes them. A deleted job loses its files at once. A deleted dataset is only marked (`status = deleted`); the cleanup removes its files and rows |
| MLflow's copy of a job (models, runs) | The cleanup removes it once the job is deleted. It goes by the `job_delete` audit events, never by "jobs missing from this database", so it is safe while a backup is being restored |
| Menu presets | Until the user deletes them |
| Prediction logs | 30 days |
| Audit events | 180 days |
| Refresh tokens | Purged 7 days after expiry/revocation |

## 7. Backups
Nightly `pg_dump` of `automl` and `mlflow`, plus `mc mirror` of the MinIO buckets (DEPLOYMENT.md §6).
