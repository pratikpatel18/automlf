# Testing — AutoML Forge

Project rule: **no phase is done until its tests pass in CI.** Every phase in [TODO.md](TODO.md) lists the tests it adds, referring to the sections below.

---

## 1. Test pyramid

```
                ▲▲▲ Integration (≈135) Postgres, MinIO, MLflow, Prefect; whole jobs: upload → Menu Card → ZIP → predict
             ▲▲▲▲▲▲ Unit + property + leakage (≈700)  pure core/ logic on synthetic DataFrames
```

| Layer | Tooling | When it runs | Target time |
|---|---|---|---|
| Unit | pytest, pytest-mock | pre-push + CI | < 2 min |
| Property | hypothesis | CI | < 3 min |
| Leakage | pytest, marker `leakage` | CI, **blocking** | < 1 min |
| Integration, with whole jobs end to end (§5.14) | pytest on the running compose stack | PRs to `main` | < 8 min |
| API | httpx `TestClient` | in unit/integration | – |
| UI | `streamlit.testing.v1.AppTest` | CI | < 1 min |
| Golden | pytest, marker `slow` | nightly + before release | < 10 min |
| Load (light) | locust (`tests/load/locustfile.py`, `requirements/load.txt`) | Phase 24, manual | – |
| Security | bandit, pip-audit, gitleaks, trivy, malicious fixtures | CI (`security.yml`) | < 3 min |

## 2. Coverage targets

| Package | Lines | Enforced |
|---|---|---|
| `core/` | ≥ 90% | in `ci.yml` |
| overall | ≥ 80% | in `ci.yml`, from the unit, property and leakage tests alone |
| `services/`, `api/` | ≥ 80% | no: the integration suite covers them, and it runs in its own workflow |

```powershell
pytest -m "not integration and not slow" --cov --cov-fail-under=80
coverage report --include="src/automl_forge/core/*" --fail-under=90
```

## 3. Configuration (`pyproject.toml`)

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra --strict-markers --durations=10"
markers = [
  "slow: long-running golden/benchmark tests",
  "integration: needs Postgres/MinIO/MLflow/Prefect",
  "leakage: data-leakage guarantees (blocking)",
]
filterwarnings = ["error::FutureWarning:automl_forge.*"]
```

```powershell
pytest -m "not integration and not slow"   # fast local loop
pytest -m leakage
pytest -m integration                       # docker compose up -d first
```

## 4. Shared test data and fixtures
- `tests/unit/core/test_packager.py`: `raw_frame()`, a small messy table (missing values, number-as-text, dates, categories); the flow and integration tests use it too. Other modules build their own small frames.
- `tests/plugins.py`: stand-in algorithm plugins. `tests/malicious.py`: the hostile files of SECURITYCHECK.md §4.
- `tests/unit/ui/conftest.py`: a fake API client with realistic answers.
- `tests/integration/conftest.py`: `settings` (skips when the stack is down), `migrated_engine` and `db` (a throwaway database per module), `client` (the real app on it). MinIO and MLflow are the ones of the stack, so the teardown removes everything the tests stored there.

## 5. Test catalogue

### 5.1 Profiler (Phases 5–6)
- One parametrized test per type rule (AGENTS.md §3), including precedence (e.g. integer `customer_no` → id_like, integer `age` → numeric).
- Stats vs pandas/scipy references; correlations capped at 30 columns.
- Task-type detection: binary, multiclass, regression, > 50 classes → V-03.
- Light profile on a 100k sample matches full-profile types on fixtures.
- Edge cases: empty frame, one row, all-NaN column → clear errors.
- **EDA:**
  - feature-vs-target statistics vs scipy references (Kruskal–Wallis, chi-square, Cramér's V, Spearman, η²); mutual-information ranking stable with the seed
  - each insight rule fires on a synthetic fixture built to trigger it, and stays silent on a control fixture
  - `eda.max_columns` and `eda.plot_sample_rows` respected; `eda.bivariate=false` → no bivariate section
  - EDA never mutates the input (frame equality before/after)
  - EDA report autoescaped

### 5.2 Cleaner (Phase 7)
- Per action: data effect + audit entry with the correct `decided_by`.
- Toggles: turning each toggle off removes that action.
- Override protection: an overridden column is never dropped by rules.
- **Property tests:** for any generated DataFrame and any valid cleaning options:
  - rows out ≤ rows in
  - target has no NaN
  - every changed or dropped column appears in the audit log
  - the cleaner is idempotent

### 5.3 Splitter & Preprocessor (Phase 8)
- Stratification within ±1%; same seed → same split.
- Leakage-suspect detection uses training rows only (spy on the index); `drop` vs `warn` behaviour.
- Pipeline order matches MENU_CARD.md §6 for each combination of model and options.
- Model-dependent auto rules: trees under `auto` get no scaler and no capper; logistic regression gets both.
- Unseen category at predict time → no exception.

### 5.4 Leakage suite (`tests/leakage/`, marker `leakage`, blocking)
1. **Sentinel:** extreme values (1e9) only in test-split rows; fitted imputer/scaler/capper statistics are unaffected.
2. **Fold isolation:** a spy transformer records the rows it was fitted on during CV; they never include the validation fold.
3. **Resampling isolation:** SMOTE/undersampling happens only inside training folds; validation-fold size is unchanged.
4. **Target encoding:** `TargetEncoder` is cross-fitted (spy).
5. **Leakage suspect:** a column = target + small noise is detected on train and dropped.
6. **Random labels (Phase 11):** shuffled target → best CV ROC AUC in [0.4, 0.6].

Tests 1–5 are added in Phase 8; test 6 in Phase 11.

### 5.5 Algorithm & metric registries (Phase 9)
- Discovery finds exactly the algorithms listed in MENU_CARD.md §8, with the same properties.
- **Plugin contract test**, auto-parametrized over every plugin × supported task: `build()` fits on 200 rows; `default_params()` valid; `search_space()` samples valid params (`study.ask()`); declared properties consistent.
- The documented example (WALKTHROUGH.md Part C) registers as one new file.
- Metrics match sklearn references; directions correct; models without `predict_proba` use `decision_function` for AUC.

### 5.6 Processing options, plan resolver & Menu Card (Phases 8 & 10)
- Each processing option builds a transformer that fits/transforms on its `applies_to` column type.
- **Precedence tests:** override > global > auto, for every step.
- **One test per validation rule V-01…V-16** (expected rule ID in the 422 body) and per warning W-01…W-07.
- **Combinatorial property test (hypothesis):** random valid `JobConfig`s → `resolve_plan()` succeeds → each pipeline fits on a 300-row fixture.
- Presets: `quick`, `balanced`, `thorough` are valid for binary, multiclass and regression.
- Menu schema snapshot test: every registry entry appears; disabled choices carry reasons (e.g. `log1p` for classification).
- `POST /jobs/plan` and the PreprocessorAgent produce the same plan when given the same statistics.
- Saved presets: CRUD + ownership.

### 5.7 Trainer & tuning (Phases 11–13)
- Trial 0 uses default params; `defaults_only` → exactly 1 trial.
- Timeout respected (≤ timeout + 20%); pruning occurs; cancellation stops after the current trial.
- `max_train_rows` sampling for svm/knn (`sampled_rows` recorded).
- Failing plugin → `failed` result, no exception raised.
- Same seed → same best params for deterministic models.
- MLflow (integration): parent + nested runs, metrics and model artifact exist. MLflow down → warning, training continues.

### 5.8 Evaluator (Phase 14)
- Ranking for both directions; tie-breakers.
- Baseline included; weak-signal and overfit warnings.
- Plots exist per task type; Plotly JSON valid.
- Registry alias `champion` set (integration).

### 5.9 Explainer (Phase 15)
- Explainer kind per plugin; feature names match `get_feature_names_out`.
- `scope=top3` explains 3 models; `local_samples` count respected; `enabled=false` → skipped.
- Forced timeout → permutation fallback + audit entry.

### 5.10 Reporter & Packager (Phases 16–17)
- Report contains all section IDs, including the Menu Card choices; PDF page count > 0.
- Autoescape: column named `<script>alert(1)</script>` renders as text.
- ZIP entries exactly match ARCHITECTURE.md §7 for each `output.*` combination.
- Self-test: extract the ZIP and run `predict.py` on sample rows in a subprocess.
- CSV formula-injection escaping.

### 5.11 Orchestration (Phase 18, integration)
- Flow with `fast_tuning` → `succeeded`; all 10 stages `succeeded`; artifacts in MinIO; MLflow runs present.
- One failing plugin → `partial_success`; all failing → `failed` with stages 7–10 `skipped`.
- Cancel mid-training → `cancelled` within 30 s.
- Transient MinIO error (injected) → retried and succeeded.
- Parallelism: two trainers overlap in time.
- A worker process killed in the middle of a job → the job turns `failed`; one that still works is left alone.

### 5.12 API (Phases 3, 4, 10, 19, 22, 23)
- Auth flows: register, login, refresh rotation, logout, lockout, generic errors.
- **IDOR suite:** every endpoint with another user's IDs → 404.
- Upload validation with every malicious fixture (SECURITYCHECK.md §4).
- 409 for results/download before completion; 429 rate limits.

### 5.13 UI (Phases 20–21)
- `AppTest`: login error; the Menu Card renders every section from a mocked `/options/menu`; choices map to the expected `JobConfig` payload; plan preview shown before Run; results tabs render for a mocked finished job.

### 5.14 End to end (Phases 21, 23, 24)
In the integration suite (`test_jobs_api.py`, `test_results_ui.py`, `test_deployments.py`): the real app, flow and storage; a thread stands in for the Prefect worker.
1. Register → upload → `quick` preset → run → leaderboard → download the ZIP.
2. House Prices with `target_transform=log1p` and a column override → RMSE reported; override visible in the cleaning log.
3. Cancel a running job.
4. A second user cannot see the first user's job.
5. Deploy → predict through the model server → drift report (Phase 23).

### 5.15 Golden benchmarks (Phase 24, marker `slow`, `balanced` preset with a 5-min budget)

| Dataset | Metric | Floor |
|---|---|---|
| Titanic | ROC AUC | ≥ 0.84 |
| Telco Churn | ROC AUC | ≥ 0.83 |
| Wine Quality | F1 macro | ≥ 0.27 (3 CV folds: class 9 has only 5 rows; 0.35 was planned, but it counted duplicate rows that leak test into train; see BENCHMARKS.md) |
| House Prices | RMSE | ≤ 32,000 |
| Adult Income | ROC AUC | ≥ 0.90 |

## 6. CI gates (merge blocked unless green)
1. `ruff check` + `ruff format --check`
2. `mypy src` (strict on `core/`)
3. Unit + property + leakage with coverage thresholds (§2)
4. bandit + pip-audit + gitleaks (+ trivy on images in `security.yml`)
5. Integration (PRs to `main`)
6. Alembic `upgrade head → downgrade base → upgrade head`

## 7. Definition of Done (every phase)
- [ ] Code with docstrings and type hints
- [ ] The phase's tests written and passing locally
- [ ] Coverage thresholds met
- [ ] CI green
- [ ] Docs updated (any file the phase touches) + CHANGELOG entry
- [ ] Manual 🔍 Verify step done
- [ ] PR squash-merged to `main`, tag `phase-NN`
