# Agents — AutoML Forge

In AutoML Forge an **agent** is an autonomous pipeline component that:
1. receives a typed input contract,
2. makes decisions with explicit, documented rules — **following the user's Menu Card choices first** ([MENU_CARD.md](MENU_CARD.md) §2),
3. produces typed outputs + artifacts,
4. records every decision in the audit log (`decided_by`: `user` | `auto` | `system`),
5. reports status to the orchestrator.

Core agents are **deterministic and rule-based** (ADR-004). Only the optional Insight Agent uses an LLM, and only to write a summary.

Each agent lives in `src/automl_forge/core/agents/<name>.py`, has no web/DB imports, and is wrapped by a Prefect task in `orchestration/tasks.py`. Before orchestration exists (Phases 7–17), agents are chained by `scripts/run_local_pipeline.py` (ADR-019).

```
 Dataset ─► Ingestion ─► Profiler ─► Cleaner ─► Splitter ─► Preprocessor ─► Trainer ×N ─► Evaluator ─► Explainer ─► Reporter ─► Packager ─► ZIP
  stage:     load         profile     clean      split       preprocess       train         compare      explain      report       package
                                                                │               │                                       ▲
                                                         plan resolver     Tuner (Optuna)                  Insight (optional, bonus B1)
```

---

## 0. Common contract

```python
@dataclass
class AuditEntry:
    stage: str            # one of the 10 stage names
    action: str           # e.g. "drop_column", "impute", "encode_onehot", "cap_outliers"
    column: str | None
    decided_by: Literal["user", "auto", "system"]
    reason: str           # human-readable, e.g. "Median: skew = 1.82 > 1"
    params: dict
    rows_affected: int | None

@dataclass
class AgentResult:
    status: Literal["succeeded", "failed", "skipped"]
    outputs: dict[str, Any]
    artifacts: list[ArtifactRef]   # (kind, name, local_path, content_type)
    audit: list[AuditEntry]
    metrics: dict[str, float]      # timings, counts
    message: str = ""

class Agent(Protocol):
    name: str
    def run(self, ctx: JobContext, **inputs) -> AgentResult: ...
```
`JobContext` holds:
- `job_id`
- `config` (validated `JobConfig`, MENU_CARD.md §14)
- `seed`
- `workdir`
- `logger`
- `cancel_check()`

---

## 1. Orchestrator — `automl_flow` (Phase 18)
- Runs agents in stage order and passes outputs between them.
- Persists stage status, artifacts and audit entries.
- Handles retries, timeout and cancellation.
- Decides the job outcome: `succeeded` / `partial_success` / `failed` / `cancelled` (ARCHITECTURE.md §4).
- Contains **no ML logic**.

Implementation notes (Phase 18):
- `automl_flow(job_id)` reads the job row, builds a `RunState` and calls the stage tasks in order. `local_flow(spec, workdir)` runs the same code with the in-memory `Store`, so tests and `python -m automl_forge.orchestration.flows --local file.csv --target T` need no Postgres or MinIO.
- **State travels in memory.** Tasks share one `RunState` (DataFrames, split, plan, results) inside the worker process; tasks use `NO_CACHE` and never persist results. Each stage writes its files under `workdir/<folder>` using the artifacts-bucket layout, and a retried `persist_task` uploads that folder (idempotent per storage key).
- **Status is written in one place**, `stage()`: `running` at entry, `succeeded` / `failed` at exit. A cancel or timeout ends the running stage as `failed` (message `cancelled`). Stages that never started end as `skipped`. `jobs.status`: all trainers failed → `failed`; some failed → `partial_success`; cancel → `cancelled`; explain disabled → only `explain` is `skipped`.
- **Training** is `train_task.map(keys, unmapped(state))` on a `ThreadPoolTaskRunner(max_workers=MAX_PARALLEL_TRAINERS)`. `model_runs.trials_done / best_cv_so_far` update after every trial through `TuningSpec.on_trial`; a failed progress write is logged, never fatal.
- **Cancellation** is cooperative: `RunState.should_stop()` asks `jobs.cancel_requested` at most once a second and is the trainers' `should_cancel`; stage boundaries always ask. A job cancelled while still `queued` ends without running a stage.
- **Retries** (2×, 10 s then 30 s) only on I/O: dataset fetch, artifact uploads, export upload. ML errors are deterministic and never retried. MLflow logging does not retry: `Tracker` already degrades to a warning, because tracking is not essential to the result.
- **Errors shown to users:** domain errors (`ValueError`, `CleaningError`, `SplitError`, `PlanValidationError`, …) as `<stage>: <message>`. Anything else is logged with its traceback and shown as `<stage>: unexpected <Type> (see the worker log)`, so internals never reach the API.
- **Global timeout** (`budget_minutes × 1.5 + 10`) is a deadline checked between trials and stages, not a Prefect `timeout_seconds`: a stage that hangs inside native code is not interrupted.
- The Prefect run ends `Completed` for `succeeded` / `partial_success`, `Failed` for a failed job and `Cancelled` for a cancelled one.
- The client and server versions differ (`prefect>=3.4,<3.5` here, server image `3-python3.11`); runs work, but pin the server image to the same minor version when upgrading.

## 2. Ingestion Agent — stage `load` (Phase 4)
- Loads the dataset Parquet.
- Applies `data.exclude_columns` (`decided_by=user`).
- Applies `data.sample_rows` as a stratified sample for classification, random for regression (`decided_by=user`). A rare class keeps at least 20 rows (or all it has), so sampling never makes it untrainable. The plan preview draws the same rows (up to its own limit of 50,000).
- Downcasts numeric dtypes.
- Verifies the target exists.
- Enforces limits: `MAX_ROWS` = 1,000,000 and `MAX_COLS` = 500 (already checked at upload; re-checked defensively).

## 3. Profiler Agent (profiling + EDA) — stage `profile` (Phases 5–6)
- **Input:** DataFrame, target.
- **Outputs:** `profile.json`, `eda.json`, `eda_report.html`, `column_types`, `warnings`, suggested `task_type`.
- The same code produces the **light profile** at upload, on a sample of ≤ 100,000 rows. It is stored in `datasets.profile_summary` and used by the Menu Card.

| Inferred type | Rule (checked in this order) |
|---|---|
| `constant` | ≤ 1 distinct non-missing value |
| `boolean` | exactly 2 distinct values within {0/1, true/false, yes/no, y/n} (case-insensitive) |
| `datetime` | datetime dtype, or object column where ≥ 90% of non-missing values parse as dates **and** < 95% parse as numbers (so years or codes stored as text stay numeric). The format is guessed from the first value, once month first and once day first; the guess that fits more of the column wins. Times with a zone become UTC |
| `id_like` | unique ratio ≥ 0.95 AND either (text with average length ≤ 50) or (integer AND (name matches `id`, `uuid`, `key`, `code`, `no`, `number` as a word/suffix OR values are strictly monotonic)). Floats are never ID-like, including decimals stored as text |
| `text` | object, average length > 50 chars, unique ratio ≥ 0.5 |
| `numeric` | numeric dtype with > 10 unique values, or text where ≥ 95% of non-missing values parse as numbers |
| `categorical` | everything else (object/category, or integer with ≤ 10 unique values) |

- **Task-type suggestion** (only if `task_type` is `null`):
  - numeric target with > 20 unique values → `regression`
  - 2 classes → `binary`
  - 3–50 classes → `multiclass`
  - > 50 classes → V-03 error
- **Warnings** (informational; they make no decisions):
  - missing > `high_missing_threshold`, constant, ID-like, text columns
  - imbalance ratio < 0.2
  - potential leakage (|corr| > 0.98 with target on the full data; the real decision is the Splitter's)

### EDA (exploratory data analysis), produced by the same stage
Computed by `core/eda/`. EDA uses the inferred types on an **in-memory copy**: numeric-as-text columns are parsed and placeholder tokens treated as missing, for analysis only. The data itself is changed only by the Cleaner.

| Part | What it contains | Option |
|---|---|---|
| 1 Overview | rows, columns, dtypes, memory, duplicate rows, total missing %, type counts | always |
| 2 Univariate | numeric: histogram + KDE, box plot, quartiles, skew, kurtosis, IQR outlier %; categorical: top-10 bar chart, rare levels, cardinality; datetime: counts over time | always |
| 3 Missing values | missing % per column (bar), missingness matrix on 1,000 sampled rows, co-missing correlation between columns | always |
| 4 Target | classification: class counts + imbalance ratio; regression: histogram, skew, a log-scale view if target ≥ 0 | always |
| 5 Feature vs target | **classification:** numeric → box/violin per class + Kruskal–Wallis p-value; categorical → target rate per category + chi-square p-value and Cramér's V. **Regression:** numeric → scatter with trend line + Spearman ρ; categorical → target box plot per category + Kruskal–Wallis and η² | `eda.bivariate` |
| 6 Association ranking | mutual information of every feature with the target (top 20 chart). Also selects which `eda.max_columns` columns get detailed plots | `eda.bivariate` |
| 7 Correlations | Pearson + Spearman heatmaps (numeric), Cramér's V (categorical), list of pairs with \|r\| > 0.9 (multicollinearity) | always |
| 8 Key insights | rule-based findings (below) | always |

Plots use a random sample of `eda.plot_sample_rows`; statistics use all rows.

**Insight rules** (deterministic; each insight names its statistic):
- strong association: Cramér's V ≥ 0.3, \|Spearman ρ\| ≥ 0.3, or η² ≥ 0.1 → "`Contract` is strongly associated with `Churn` (Cramér's V 0.41)"
- informative missingness: missing flag vs target chi-square p < 0.01
- multicollinearity: pair with \|r\| > 0.9
- skewed feature: \|skew\| > 1 (hint: the `yeo_johnson` skew transform in the Menu Card)
- high cardinality: > 50 levels (hint: target encoding)
- imbalance: ratio < 0.2 (hint: the imbalance options)

Implementation notes: mutual information pools categorical levels beyond the 20 most common (MI is biased upward for near-unique columns); informative missingness uses Mann–Whitney instead of chi-square when the target is numeric; the leakage hint checks numeric features only; classification numeric features use η² as their effect size; plots are ranked by mutual information.

**EDA is descriptive only (ADR-021).** It uses the target on the full dataset, so **no automatic decision is based on it**. Decisions that use the target (leakage suspects, auto rules) are computed on the training split by the Splitter and Preprocessor.

## 4. Cleaner Agent — stage `clean` (Phase 7)
Stateless, pre-split. Each action runs only if its Menu Card toggle is on (MENU_CARD.md §5). Column-type overrides from `column_overrides` are applied first (`decided_by=user`).

| Order | Action | Toggle | `decided_by` | Audit reason example |
|---|---|---|---|---|
| 1 | Apply column `type` overrides (incl. `exclude`) | `column_overrides` | user | "User set `SeniorCitizen` → categorical" |
| 2 | Normalise missing tokens | `normalize_missing_tokens` | auto | "11 blank strings in `TotalCharges` → missing" |
| 3 | Drop rows with missing target | mandatory | system | "312 rows had no target" |
| 4 | Drop exact duplicate rows | `drop_duplicates` | auto | "Removed 22 duplicate rows" |
| 5 | Coerce numeric-looking text | `coerce_numeric_text` | auto | "`TotalCharges`: 99.8% parse as numbers" |
| 6 | Drop constant columns | `drop_constant` | auto | "Only one distinct value" |
| 7 | Drop ID-like columns | `drop_id_like` | auto | "Unique for every row" |
| 8 | Drop high-missing columns | `drop_high_missing` + threshold | auto | "74% missing > 60%" |
| 9 | Datetime → parts (or drop if toggle off) | `datetime_features`, `datetime_parts` | auto | "`signup_date` → 5 features" |
| 10 | Drop free-text columns | mandatory in v1 | system | "Free text not supported in v1" |

A column overridden by the user is never dropped by rules 6–9 (the override wins). The audit records "kept: user override".
**Outputs:** `cleaned.parquet`, `cleaned.csv` (formula-escaped), audit entries, before/after shape.

Implementation notes (Phase 7):
- Actions 2–10 repeat until nothing changes (at most 5 passes). This makes cleaning idempotent: dropping an ID column can reveal duplicate rows (Telco: the 22 duplicates only appear once `customerID` is gone), and dropping rows can make a column constant.
- A column with any override entry is protected from rules 6–8 and 10; the audit gets one `keep_column` entry (`decided_by=user`) saying which rule it escaped. A column forced to `datetime` is still expanded into parts, even if `datetime_features` is off.
- Datetime parts that never vary (e.g. `year` for one year of data) are not created when `drop_constant` is on.
- Numeric text is parsed with `inf` treated as missing. The target is coerced like any column; rows whose target then fails to parse are dropped in the next pass.
- The default `missing_tokens` leave out `"None"` on purpose: it is a real category in some datasets (Ames `MasVnrType`). Add it in the Menu Card if your data uses it as a placeholder.

## 5. Splitter Agent — stage `split` (Phase 8)
- Hold-out split with `evaluation.test_size`:
  - stratified for classification
  - shuffled for regression
  - `random_state = seed`
- **Leakage suspects** are computed on **training rows only**:
  - a numeric feature with |corr| > 0.98 to the target, or
  - a single feature that predicts the target with > 0.99 accuracy (classification) or R² > 0.98 (regression), using a depth-3 decision tree.
- Action follows `cleaning.leakage_suspects`: `drop` (the default, so `decided_by=auto`) or `warn` (`decided_by=user`, W-05).
- Checks V-03 (class counts per fold) and V-10 (SMOTE feasibility) on the real split.
- **Output:** `split_indices.json` + audit entry `split` (`decided_by=system`, train/test sizes, stratified, seed).

## 6. Preprocessor Agent — stage `preprocess` (Phase 8)
1. Computes **column statistics on the training split**: missing %, skew, IQR outlier %, cardinality, imbalance ratio.
2. Calls the **plan resolver** `core/planning.resolve_plan(stats, config, task_type, plugins)`, the same function used by `POST /jobs/plan`.
3. Precedence for every column and step: **column override > explicit global choice > auto rule**. Choices and auto rules are in MENU_CARD.md §6.
4. Saves `resolved_plan.json` (also stored in `jobs.resolved_plan`) and writes `preprocessing` audit entries.
5. Returns a **pipeline factory** `make_pipeline(plugin) -> Pipeline` in the order of MENU_CARD.md §6. Each trainer gets a fresh, unfitted pipeline. Model-dependent auto rules (scaling, outlier capping, class weights vs SMOTE) are resolved per plugin.

Implementation notes (Phase 8):
- `resolve_plan(stats, options, overrides, task_type, plugins, cv_folds=5)` takes the stats dict described at the top of `core/planning.py`; the plan preview builds it the same way, from the training split of its sample. `plugins` need only `key`, `needs_scaling`, `supports_class_weight` (and optionally `explainer`).
- Splitter: the single-feature tree test uses *balanced* accuracy (> 0.99) so that an extremely imbalanced target is not flagged by every column; it looks at no more than 50,000 training rows (`shortcut:`). Categorical features are tested through their integer codes.
- Missing-value flags are a separate `MissingIndicator` branch (not `add_indicator`), so cappers and scalers never touch them.
- Columns with identical choices are grouped into one transformer branch. KNN imputation therefore sees only the columns of its group.
- Under `auto`, a failed SMOTE feasibility check falls back to no resampling (`decided_by=system`); an explicit `smote` is rejected with V-10.
- Tuning parameter names are `model__*`, or `regressor__model__*` when a target transform wraps the pipeline.
- SMOTE runs on the encoded feature space, so one-hot columns are interpolated like numbers.

## 7. Trainer Agent + Tuner — stage `train` (Phases 11–13)
One trainer per selected algorithm. They run concurrently under Prefect (Phase 18) and sequentially in the local runner.

1. If `plugin.max_train_rows` is set and the training split is larger, take a stratified sample (W-03, audit entry).
2. Cross-validation: `StratifiedKFold` (classification) or `KFold` (regression), `evaluation.cv_folds`, shuffled with the seed.
3. Trial 0 = `plugin.default_params()`.
4. If `tuning.mode = optuna`: TPE + MedianPruner, stopping at the timeout (ARCHITECTURE.md §10), `max_trials_per_algorithm`, or cancellation.
5. Refit the best params on the full training split. Evaluate once on the test split with **all** task metrics.
6. Measure fit time, inference latency per 1,000 rows (median of 5), and serialized size.
7. Log to MLflow: parent run per algorithm, nested run per trial (Phase 13).
8. Save `pipeline.joblib`. Update `model_runs` after every trial.

Exceptions are caught: `model_runs.status = failed` with the error, and other trainers continue.

Implementation notes (Phase 9):
- Plugins receive integer class labels 0..k-1: the Trainer must label-encode the target (XGBoost requires it) and keep the mapping for the inference kit. Parameters are merged as `{**plugin.default_params(task), **plugin.search_space(trial, task)}`.
- `mlp` stores its layers as a string (`"64-32"`) so parameters stay JSON; `random_forest` and `extra_trees` default `max_features` per task.
- Models without usable `predict_proba` (SVC) are scored with `metrics.get_scores`: decision values for AUC/PR-AUC, softmax for multiclass AUC, and no log loss.
- The plugin contract tests use `study.ask()` samples instead of `FixedTrial`.

Implementation notes (Phase 11):
- `train_algorithm(plugin, make_pipeline, X_train, y_train, X_test, y_test, task, metric=, cv_folds=, seed=, out_dir=, params=)` returns a `ModelResult`; it never raises. `params` (merged over the defaults) is the hook Phase 12's Optuna loop uses.
- Class labels are encoded from the training split (`ModelResult.classes`, label i = `classes[i]`): the saved pipeline predicts integers, so the inference kit must map them back.
- If the ranking metric cannot be computed for a model (e.g. `log_loss` on SVC), `cv_mean` is `None` and the model ranks last.
- Latency is the median of 5 predictions of up to 1,000 test rows, in ms per 1,000 rows. CV runs sequentially, so fit time for 14 algorithms on large data is a Phase 18 (parallel) concern.

Implementation notes (Phase 12):
- `train_algorithm(..., tuning=TuningSpec(...))`: `None` = one default-params trial. `ModelResult` gains `n_trials`, `n_pruned`, `tuning_stopped` (`defaults_only`, `max_trials`, `timeout`, `cancelled`, `no_score`) and `trials` (the Phase 13 MLflow nested runs read this).
- `max_trials_per_algorithm` counts trial 0. The timeout counts from the start of `tune`, trial 0 included; a trial in flight is aborted at the next fold boundary, so the overrun is at most one fold fit.
- Trial 0 is not shown to the TPE sampler or the pruner (the defaults are not always inside the search space, e.g. `max_depth=None`), so the first 5 sampled trials are never pruned. The best of trial 0 and all completed trials is refit, which is why a tuned model is never worse than the defaults in CV.
- The cancel check is a plain callable (`should_cancel`); Phase 18 wires it to the job's cancel flag.

Implementation notes (Phase 13):
- `tracking.mlflow_client.Tracker(uri, job_id)` is called *after* training, not inside `train_algorithm`: the trainer stays pure and the Prefect task (Phase 18) logs with retries. It reads `ModelResult.trials` and loads the saved `pipeline.joblib` for `log_model`.
- Every method returns `None` and logs a warning instead of raising when MLflow is down; an HTTP URI is pinged first so a dead server does not stall on MLflow's retries.
- `register_champion(run_id)` registers `job-<id>-best` and sets alias `champion`. Choosing *which* run is best is Phase 14's job; the local runner uses a naive best-CV pick.
- Dependency is `mlflow-skinny` (client only); the server image in `docker/mlflow` keeps the full package.

## 8. Evaluator Agent — stage `compare` (Phase 14)
- **Leaderboard:**
  - ranked by `evaluation.metric`, direction-aware
  - ties broken by lower CV std, then faster inference
  - always includes a dummy baseline (`DummyClassifier(strategy="prior")` / `DummyRegressor(strategy="mean")`), shown but not ranked
- **Plots** (PNG for reports, Plotly JSON for the UI):
  - classification: confusion matrix, ROC, PR, calibration
  - regression: predicted vs actual, residual histogram, residuals vs predicted
- **Warnings:** CV–test gap > 0.10 (overfit/unstable); best model ≤ baseline + 0.02 on the metric scale (weak signal).
- **Registry:** registers the best pipeline as MLflow model `job-<job_id>-best` with alias `champion`.

Implementation notes (Phase 14):
- `evaluate(results, y_train, y_test, task, metric)` ranks by **CV score**, never the test score, so the test column stays an unbiased estimate. A model with no CV score (e.g. `log_loss` on SVC) ranks last; failed models go to `failed`.
- Warning thresholds are absolute for higher-is-better metrics (bounded) and **relative** for lower-is-better ones (RMSE, log loss): an absolute 0.10 gap on RMSE in dollars would fire for every model. Weak signal = the best test score does not beat the baseline by more than 0.02 (relative for lower-is-better).
- Plots are one-vs-rest per class (binary: the positive class only). Calibration needs probabilities, so decision-value models (SVC) get no calibration plot. A plot failure for one model is logged and skipped.
- The evaluator does not touch MLflow: the caller registers `Evaluation.best` with `Tracker.register_champion`.

## 9. Explainer Agent — stage `explain` (Phase 15)
- **Skipped** if `explainability.enabled = false` or no model succeeded.
- Explains the best model, or the top 3 if `scope = top3`.
- Maps transformed feature names back via `get_feature_names_out()`. With PCA, features are components (W-02).
- **Explainer choice** by `plugin.explainer`:
  - `TREE` → `shap.TreeExplainer`
  - `LINEAR` → `shap.LinearExplainer`
  - `KERNEL` → `shap.KernelExplainer` with a 100-row k-means background and 200 explained test rows
- **Outputs:** global bar, beeswarm, dependence plots for the top 3 features, `local_samples` waterfall plots, `shap_values.npz`, `top_features.json`.
- **Timeout** 120 s per model → falls back to `permutation_importance` (audit entry, `decided_by=system`).

Implementation notes (Phase 15):
- `explain(order, results, X_test, y_test, task, options, out_dir)`: `order` is the leaderboard order (`Evaluation.items`); `scope=best` takes the first succeeded model, `top3` the first three. SHAP runs on the pipeline's transformed features (`pipe[:-1].transform`, names from `get_feature_names_out`); a pipeline without names gets `x0, x1, …`.
- Explained class: positive class (binary), per-class values averaged for the global ranking (multiclass), plain (regression). Tree models report probabilities, boosters log-odds, so importances compare within a model, not across models.
- Row caps: tree/linear SHAP explains at most 300 test rows (a 300-tree random forest costs ~0.2 s per row, so 1,000 rows blew the 120 s budget on Telco); Kernel uses a 100-row k-means background and 200 rows.
- Timeout shortcut: SHAP runs in a daemon thread, which cannot be killed. A timed-out run keeps burning CPU in the background while the permutation fallback runs; move it to a subprocess if that matters.
- The fallback scores with the estimator's own `score` (accuracy / R²), not the ranking metric, and reports original columns (`feature_space = "original"`).

## 10. Reporter Agent — stage `report` (Phase 16)
- Renders `templates/report.html.j2` with autoescape.
- **Sections:** summary, Menu Card choices, data profile, cleaning & preprocessing log, leaderboard, evaluation, explainability, warnings, reproducibility.
- Converts to PDF with WeasyPrint, according to `output.report_formats`.
- Writes `model_card.md`: intended use, data, metrics, limitations, privacy note.
- Calls the Insight Agent if enabled.

Implementation notes (Phase 16):
- `generate_report(ReportInput, formats, out_dir)` is pure rendering: the caller hands over the profile, resolved plan, audit entries, `Evaluation`, `ExplainResult`, split sizes, seed, warnings and the Menu Card choices as a plain dict. It writes `model_card.md` always and `report.html` / `report.pdf` per `output.report_formats` (the PDF is built from the HTML, so `["pdf"]` alone works).
- Charts are the PNGs the evaluator and explainer already wrote, embedded as base64 data URIs: the HTML is self-contained and needs no JavaScript, which WeasyPrint cannot run. (The EDA report still loads plotly.js from a CDN.)
- A PDF that cannot be built gives a warning and a `system` audit entry, and the HTML and model card are still written. That covers a missing GTK3/Pango (`OSError`) and library mismatches: WeasyPrint 62 with pydyf >= 0.11 raises `AttributeError`, which is why `pydyf<0.11` is pinned.
- The model card is not escaped (it is markdown); it states in the privacy note when the model is k-nearest neighbours, which stores training rows.
- The Insight Agent is a bonus phase (B1) and is not called yet.

## 11. Packager Agent — stage `package` (Phase 17)
- Builds the ZIP layout in ARCHITECTURE.md §7, according to the `output.*` options.
- Writes:
  - `config.yaml` (full JobConfig + resolved plan summary + library versions)
  - `feature_schema.json`
  - the inference kit from templates
  - pinned `requirements.txt`
- **Self-test:** runs `inference/predict.py` from the staged folder in a fresh subprocess on 5 test rows. If it fails, the stage fails.
- Uploads to `exports/`, stores the SHA-256 checksum, creates the `exports` row.

Implementation notes (Phase 17):
- `build_package(PackageInput, out_dir)` stages the folder, self-tests it, zips it and returns the path, the SHA-256 and the entry list. It does no upload and no `exports` row: that belongs to the Prefect task (Phase 18). The staging folder is always removed, and a failed self-test leaves no ZIP.
- **Pickles need `automl_forge`.** The pipeline refers to classes such as `BooleanMapper`, so the ZIP vendors the modules a pickle names (found by scanning it) plus their `automl_forge` imports into `inference/automl_forge/`, with empty `__init__.py` files. `predict.py` puts that folder first on `sys.path`. Third-party libraries the pickle needs (xgboost, lightgbm, imbalanced-learn) are detected the same way and pinned.
- **Cleaning at inference.** Cleaning runs before the split, so the pipeline expects cleaned columns. `feature_schema.json` carries the recipe `predict.py` repeats on raw rows: missing-value tokens, the columns that were read as numbers, those read as text (such as a 0/1 column set to Categorical), and datetime columns with their format and parts. `predict.py` reads a CSV like the upload does: only an empty cell is missing, so a category may be called "None". Extra columns are ignored; missing columns become NaN, and a value that is not the number or date its column needs counts as missing, both with a warning on stderr. Rows are not dropped and duplicates are not removed.
- **Self-test:** a subprocess runs `inference/predict.py` on 5 raw rows with `AUTOML_SELFTEST=1`, which makes `predict.py` fail if any `automl_forge` module came from outside the ZIP, so a developer install cannot hide a missing vendored module. It also checks the row count, empty predictions and probabilities summing to 1.
- Not covered: the `Dockerfile` is not built in tests; `app.py` is only smoke-tested by hand.

## 12. Insight Agent — inside stage `report` (bonus phase B1, optional)
- Enabled by `INSIGHT_AGENT_ENABLED=true` + provider credentials.
- **Input (aggregates only):** profile summary, audit log, leaderboard, top-10 SHAP features with direction. No raw rows.
- **Output:** 150–300 words of "Key findings" + "Caveats" → `insights.md`.
- **Guardrail:** every number in the output must appear in the input JSON. Otherwise the text is discarded and a template summary is used.

---

## Agent ↔ code ↔ phase map

| Agent | Module | Prefect task | Stage | Phase |
|---|---|---|---|---|
| Ingestion | `core/agents/ingestion.py` | `load_dataset` | load | 4 |
| Profiler | `core/agents/profiler.py` | `profile_data` | profile | 5–6 |
| Cleaner | `core/agents/cleaner.py` | `clean_data` | clean | 7 |
| Splitter | `core/agents/splitter.py` | `split_data` | split | 8 |
| Preprocessor + plan resolver | `core/agents/preprocessor.py`, `core/planning.py` | `build_preprocessor` | preprocess | 8 (resolver exposed via API in 10) |
| Trainer + Tuner | `core/agents/trainer.py`, `core/tuning.py` | `train_algorithm` | train | 11–13 |
| Evaluator | `core/agents/evaluator.py` | `compare_models` | compare | 14 |
| Explainer | `core/agents/explainer.py` | `explain_models` | explain | 15 |
| Reporter | `core/agents/reporter.py` | `generate_report` | report | 16 |
| Packager | `core/agents/packager.py` | `package_zip` | package | 17 |
| Orchestrator | `orchestration/flows.py` | `automl_flow` | all | 18 |
| Insight (optional) | `core/agents/insight.py` | called by `generate_report` | report | B1 |
