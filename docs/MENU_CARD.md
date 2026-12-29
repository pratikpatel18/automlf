# Menu Card — AutoML Forge

The **Menu Card** is where the user chooses how a dataset is processed and modelled: which cleaning steps to run, how to impute, encode, scale and handle outliers, which algorithms to try, which metric to optimise, how much to explain and what goes into the ZIP.

**This file is the single source of truth for every user option, its choices, defaults, "Auto" rules and validation rules.** The other docs link here instead of repeating the lists:
- API.md (`JobConfig` request body)
- AGENTS.md (how agents apply the choices)
- FEATURES.md (section C)
- the UI wizard (WALKTHROUGH.md)

---

## 1. How it works

```
 ┌───────────────── Menu Card wizard (UI page "New Job") ─────────────────┐
 │ 1 Data → 2 Preset → 3 Cleaning → 4 Preprocessing → 5 Columns            │
 │ → 6 Models → 7 Tuning → 8 Output → 9 Review & run (check, then Run)     │
 └─────────────────────────────────────────────────────────────────────────┘
        ▲ GET /options/menu         ▲ POST /jobs/plan          ▲ POST /jobs
        │ (choices, defaults,       │ (dry run: what will      │ (validated JobConfig
        │  recommendations)         │  happen to each column)  │  → pipeline runs)
```

- The UI **does not hard-code any option**. It renders whatever `GET /api/v1/options/menu` returns. That response is built from three server-side registries: the algorithm registry, the metric registry and the processing-option registry (ARCHITECTURE.md §8–§9).
- Every option has an **`auto`** choice (or a safe default), so a user can click **Run** right after choosing the target.
- **Review & run** calls `POST /jobs/plan`. It shows, column by column, what will happen and *why*, before any compute is spent.

## 2. Resolution rule — who decides

For every column and every step, the decision is taken in this order:

```
1. Column override (section 5)    ← most specific, wins
2. Explicit global choice          (e.g. numeric_imputation = "median")
3. "auto" rule                     (documented in the tables below)
```

Every resulting action goes into the audit log with `decided_by`:
- `user`: from steps 1–2
- `auto`: from step 3
- `system`: mandatory actions, such as dropping rows with a missing target

Plan preview vs real run (ADR-020):
- `POST /jobs/plan` runs the real cleaning, split and "auto" rules, on at most 50,000 rows.
- The real job does the same on all rows and stores the final decisions in `jobs.resolved_plan`.
- So they can differ only for larger datasets, and only for borderline statistics (e.g. a skew of 0.98 vs 1.02). The Results → Cleaning Log tab always shows the real decisions.

## 3. Presets

| Preset | Algorithms | Tuning | Budget | CV folds | Explain | Everything else |
|---|---|---|---|---|---|---|
| `quick` | binary/multiclass: logistic_regression, random_forest, lightgbm · regression: ridge, random_forest, lightgbm | `defaults_only` | 2 min | 3 | best, 3 local | defaults |
| `balanced` **(default)** | binary/multiclass: logistic_regression, random_forest, xgboost, lightgbm · regression: ridge, random_forest, xgboost, lightgbm | `optuna` | 10 min | 5 | best, 5 local | defaults |
| `thorough` | all algorithms compatible with the task | `optuna` | 30 min | 5 | top3, 10 local | defaults |
| `custom` | user edits any field | | | | | |
| saved preset | a user's own saved Menu Card (`menu_presets` table) | | | | | |

Choosing a preset fills the form. Every option you change afterwards gets a "You" mark, and step 9 lists the changes.

## 4. Section A — Dataset & target (`target`, `task_type`, `data.*`)

| Key | Choices / range | Default | Notes |
|---|---|---|---|
| `target` | any column of the dataset | – (required) | UI shows class balance or distribution on selection |
| `task_type` | `null` (auto), `binary`, `multiclass`, `regression` | `null` | Auto rule: numeric with > 20 unique values → regression; exactly 2 classes → binary; 3–50 classes → multiclass; > 50 classes → error V-03 |
| `data.exclude_columns` | list of columns | `[]` | Removed before anything else (`decided_by=user`) |
| `data.sample_rows` | `null` or 1,000–1,000,000 | `null` (use all rows) | Random sample for fast experiments. Classes keep their share; a rare class keeps at least 20 rows |
| `data.seed` | int 0–2³¹ | 42 | Used for every random operation |

## 5. Section B — Cleaning (`cleaning.*`)

Cleaning runs **before** the train/test split and is **stateless**: no statistics are learned from the data (ARCHITECTURE.md §6).

| Key | Choices | Default | What it does |
|---|---|---|---|
| *(mandatory)* drop rows with missing target | – | always | `decided_by=system` |
| `drop_duplicates` | true / false | true | Removes exact duplicate rows |
| `normalize_missing_tokens` | true / false | true | Turns placeholder strings into missing values |
| `missing_tokens` | list (≤ 20 items, each ≤ 20 chars) | `["", "NA", "N/A", "null", "?", "-"]` | Matched after trimming whitespace, case-insensitive |
| `coerce_numeric_text` | true / false | true | Converts text columns where ≥ 95% of non-missing values parse as numbers |
| `drop_constant` | true / false | true | Drops columns with ≤ 1 distinct value |
| `drop_id_like` | true / false | true | Drops ID-like columns (profiler rule, AGENTS.md §3) |
| `drop_high_missing` | true / false | true | Drops columns with missing share above the threshold |
| `high_missing_threshold` | 0.30–0.95 | 0.60 | |
| `datetime_features` | true / false | true | Expands datetime columns into parts, then drops the raw column. If false, datetime columns are dropped |
| `datetime_parts` | subset of `year, month, day, dayofweek, is_weekend, hour` | `year, month, day, dayofweek, is_weekend` | |
| `leakage_suspects` | `drop` / `warn` | `drop` | Detected on the **training split** (AGENTS.md §5) |

Free-text columns (avg length > 50 chars and unique ratio ≥ 0.5) are always dropped in v1 (`decided_by=system`, ADR-001).

## 6. Section C — Preprocessing (`preprocessing.*`)

Preprocessing is **stateful**. Everything here is fitted **inside the model pipeline**, on training folds only (ADR-003).

| Key | Choices | Default | Auto rule / notes |
|---|---|---|---|
| `numeric_imputation` | `auto`, `mean`, `median`, `most_frequent`, `constant_zero`, `knn` | `auto` | auto: median if \|skew\| > 1 else mean. `knn` = KNNImputer(k=5), only ≤ 100,000 training rows (V-08) |
| `categorical_imputation` | `auto`, `most_frequent`, `constant_missing` | `auto` | auto: most_frequent if missing ≤ 5% else constant `"__missing__"` |
| `missing_indicators` | `auto`, `on`, `off` | `auto` | auto: add an indicator column for numeric columns with > 5% missing |
| `outliers` | `auto`, `none`, `iqr_cap`, `zscore_cap` | `auto` | auto: `iqr_cap` (1.5×IQR) for columns with > 1% outliers, **only in pipelines of scale-sensitive models** (`needs_scaling=true`); trees get `none`. Capping only — rows are never removed (ADR-017). `zscore_cap` caps at mean ± 3σ |
| `skew_transform` | `none`, `yeo_johnson` | `none` | `yeo_johnson` applies PowerTransformer to numeric columns with \|skew\| > 1 |
| `scaling` | `auto`, `standard`, `minmax`, `robust`, `none` | `auto` | auto: StandardScaler only for `needs_scaling` models. An explicit choice applies to all models |
| `encoding` | `auto`, `onehot`, `ordinal`, `target` | `auto` | auto: one-hot if levels ≤ `max_onehot_levels`, else target encoding. `onehot` rejected if any categorical has > 100 levels (V-09) |
| `max_onehot_levels` | 2–100 | 15 | One-hot uses `handle_unknown="ignore"`, `min_frequency=0.01` |
| `feature_selection.method` | `none`, `variance`, `mutual_info`, `model_based` | `none` | variance: VarianceThreshold(0.01) · mutual_info: SelectPercentile · model_based: SelectFromModel(ExtraTrees, 100 trees) |
| `feature_selection.keep_percent` | 10–100 | 80 | Used by `mutual_info` and `model_based` |
| `pca.enabled` | true / false | false | Forces standard scaling before PCA. Warning W-02: SHAP then explains components, not original columns |
| `pca.variance` | 0.50–0.99 | 0.95 | Variance to keep |
| `imbalance` | `auto`, `class_weight`, `smote`, `undersample`, `none` | `auto` | Classification only. auto: if minority/majority ratio < 0.2 → class weights for models that support them, else SMOTE; otherwise none. Explicit `class_weight`: models without class-weight support get none, shown as a plan step (`decided_by=system`) |
| `target_transform` | `none`, `log1p`, `yeo_johnson` | `none` | Regression only; `TransformedTargetRegressor`. `log1p` requires target ≥ 0 (V-07) |

### Pipeline order (one pipeline per selected algorithm)

```
ColumnTransformer
 ├─ numeric:     imputer(+indicator) → outlier capper → skew transform → scaler
 ├─ categorical: imputer → encoder (one-hot | ordinal | target)
 └─ boolean:     map to 0/1
→ feature selection → PCA → sampler (SMOTE | RandomUnderSampler)   [imblearn Pipeline if sampler]
→ model                                                            [wrapped in TransformedTargetRegressor if target_transform]
```

## 7. Section D — Column overrides (`column_overrides`)

A table in the UI listing every column with its detected type. For any column, the user can override:

| Field | Allowed values | Applies to |
|---|---|---|
| `type` | `numeric`, `categorical`, `boolean`, `datetime`, `exclude` | any column except the target |
| `imputation` | numeric: `mean`, `median`, `most_frequent`, `constant_zero`, `knn` · categorical: `most_frequent`, `constant_missing` | columns of that final type |
| `encoding` | `onehot`, `ordinal`, `target` | categorical columns |
| `outliers` | `none`, `iqr_cap`, `zscore_cap` | numeric columns |

Example: `"SeniorCitizen": {"type": "categorical", "encoding": "onehot"}` treats a 0/1 integer column as a category.

## 8. Section E — Algorithms (`algorithms`)

The menu shows only algorithms that support the task type. Source: the algorithm plugin registry (ARCHITECTURE.md §8).

| Key | Display name | Tasks | Speed | Interpretability | needs_scaling | class_weight | Explainer | Notes |
|---|---|---|---|---|---|---|---|---|
| `logistic_regression` | Logistic Regression | B, M | fast | high | yes | yes | LINEAR | |
| `ridge` | Ridge Regression | R | fast | high | yes | – | LINEAR | |
| `elastic_net` | Elastic Net | R | fast | high | yes | – | LINEAR | covers Lasso (l1_ratio=1) |
| `decision_tree` | Decision Tree | B, M, R | fast | high | no | yes | TREE | |
| `random_forest` | Random Forest | B, M, R | medium | medium | no | yes | TREE | |
| `extra_trees` | Extra Trees | B, M, R | medium | medium | no | yes | TREE | |
| `gradient_boosting` | Gradient Boosting | B, M, R | slow | medium | no | no | TREE | |
| `hist_gradient_boosting` | Hist Gradient Boosting | B, M, R | fast | medium | no | yes | TREE | handles NaN natively |
| `xgboost` | XGBoost | B, M, R | medium | medium | no | no | TREE | `imbalance=auto` gives it SMOTE (no class-weight param for multiclass) |
| `lightgbm` | LightGBM | B, M, R | fast | medium | no | yes | TREE | |
| `svm` | Support Vector Machine | B, M, R | slow | low | yes | yes | KERNEL | trains on a stratified sample of ≤ 20,000 rows |
| `knn` | K-Nearest Neighbours | B, M, R | medium | low | yes | no | KERNEL | trains on a sample of ≤ 20,000 rows |
| `naive_bayes` | Gaussian Naive Bayes | B, M | very fast | medium | no | no | KERNEL | |
| `mlp` | Neural Network (MLP) | B, M, R | slow | low | yes | no | KERNEL | sklearn MLP |

B = binary, M = multiclass, R = regression. The UI also offers **Select recommended** (the `balanced` preset set) and **Select all**.

## 9. Section F — Tuning (`tuning.*`)

| Key | Choices / range | Default | Notes |
|---|---|---|---|
| `mode` | `optuna`, `defaults_only` | `optuna` | `defaults_only` = one trial per algorithm with plugin default params |
| `budget_minutes` | 1–60 | 10 | Whole job. Split across algorithms (ARCHITECTURE.md §10) |
| `max_trials_per_algorithm` | 5–500 | 50 | Optuna stops at whichever comes first: trials or time |

## 10. Section G — Evaluation (`evaluation.*`)

| Key | Choices / range | Default |
|---|---|---|
| `metric` | per task type (below) | binary `roc_auc` · multiclass `f1_macro` · regression `rmse` (ADR-014) |
| `cv_folds` | 3, 5, 10 | 5 |
| `test_size` | 0.10–0.40 | 0.20 |

| Task | Metrics (key — direction) |
|---|---|
| binary | `roc_auc` ↑, `pr_auc` ↑, `f1` ↑, `accuracy` ↑, `balanced_accuracy` ↑, `precision` ↑, `recall` ↑, `mcc` ↑, `log_loss` ↓ |
| multiclass | `f1_macro` ↑, `f1_weighted` ↑, `accuracy` ↑, `balanced_accuracy` ↑, `roc_auc_ovr` ↑, `log_loss` ↓ |
| regression | `rmse` ↓, `mae` ↓, `r2` ↑, `medae` ↓, `mape` ↓ (only if the target has no zeros, V-05) |

The chosen metric ranks the leaderboard. All metrics for the task are always computed and shown.

## 11. Section H — EDA & explainability (`eda.*`, `explainability.*`)

EDA is always produced by the `profile` stage (AGENTS.md §3). These options only control its size and depth:

| Key | Choices / range | Default | Notes |
|---|---|---|---|
| `eda.bivariate` | true / false | true | Feature-vs-target analysis (plots + statistical tests) |
| `eda.max_columns` | 10–100 | 30 | Columns given detailed plots, ranked by association with the target. Statistics are computed for all columns |
| `eda.plot_sample_rows` | 1,000–50,000 | 5,000 | Rows sampled for scatter/box plots. Statistics use all rows |


| Key | Choices / range | Default | Notes |
|---|---|---|---|
| `enabled` | true / false | true | If false, the `explain` stage is `skipped` |
| `scope` | `best`, `top3` | `best` | Models that get SHAP analysis |
| `local_samples` | 0–20 | 5 | Individual test rows explained with waterfall plots |

## 12. Section I — Output (`output.*`)

| Key | Choices | Default | Notes |
|---|---|---|---|
| `report_formats` | non-empty subset of `pdf`, `html` | `["pdf", "html"]` | |
| `include_cleaned_data` | true / false | true | Set false for sensitive data: the ZIP then leaves out the cleaned data, the notebook and the EDA report. Some models keep training rows themselves: see W-07 |
| `include_eda_report` | true / false | true | `reports/eda_report.html` in the ZIP; needs `include_cleaned_data`, because its charts show rows |
| `models` | `best`, `all` | `best` | `all` adds every successful pipeline under `model/all/<algorithm>.joblib` |

## 13. Validation rules

**Errors** return `422` from `POST /jobs/plan` and `POST /jobs` (API.md). **Warnings** are returned by `/jobs/plan` and shown in the report.

| ID | Rule |
|---|---|
| V-01 | `target` exists, is not excluded and is not overridden to `exclude` |
| V-02 | `task_type` fits the target: regression needs a numeric target; binary needs exactly 2 classes |
| V-03 | Classification: 2–50 classes; every class has ≥ `cv_folds` rows in the training split |
| V-04 | ≥ 1 algorithm; all keys exist and support the task type; no duplicates |
| V-05 | `metric` supports the task type; `mape` requires a target with no zeros |
| V-06 | `imbalance` must be `auto` or `none` for regression (`auto` is ignored) |
| V-07 | `target_transform` must be `none` for classification; `log1p` requires target ≥ 0 |
| V-08 | `knn` imputation (global or override) requires ≤ 100,000 training rows |
| V-09 | `encoding = onehot` (global or override) rejected if a selected column has > 100 levels |
| V-10 | `smote` requires the minority class to have ≥ 6 rows in every CV training fold |
| V-11 | `column_overrides` keys exist, are not the target, and each field is allowed for the column's final type |
| V-12 | `exclude_columns` exist and do not contain the target; ≥ 1 feature column remains after exclusions and cleaning |
| V-13 | Numeric ranges as listed in this file (budget, trials, folds, test size, thresholds, levels, percents, variance, EDA columns and plot rows, local samples, sample rows) |
| V-14 | `missing_tokens` ≤ 20 items, each ≤ 20 characters |
| V-15 | `report_formats` is a non-empty subset of `pdf`, `html` |
| V-16 | User has fewer than `MAX_ACTIVE_JOBS_PER_USER` queued/running jobs (`POST /jobs` only) |

| ID | Warning |
|---|---|
| W-01 | `ordinal` encoding used with linear models (implies a false order) |
| W-02 | PCA enabled: explanations refer to components, not original columns |
| W-03 | `svm`/`knn` selected with > 20,000 training rows: they train on a sample |
| W-04 | `defaults_only` tuning with `thorough`-sized budgets: unused budget |
| W-05 | Profiler leakage suspects present and `leakage_suspects = warn` |
| W-06 | Severe imbalance (ratio < 0.05) and `imbalance = none` |
| W-07 | `include_cleaned_data = false` with `svm`, `knn` or KNN imputation: the exported model itself keeps training rows |

## 14. Full `JobConfig` example (balanced preset, two overrides)

```json
{
  "dataset_id": "4c1d2e9a-7f3b-4a51-9d0e-2b6c1f0e9a11",
  "name": "Churn v1",
  "preset": "custom",
  "target": "Churn",
  "task_type": null,
  "data": { "exclude_columns": [], "sample_rows": null, "seed": 42 },
  "cleaning": {
    "drop_duplicates": true,
    "normalize_missing_tokens": true,
    "missing_tokens": ["", "NA", "N/A", "null", "?", "-"],
    "coerce_numeric_text": true,
    "drop_constant": true,
    "drop_id_like": true,
    "drop_high_missing": true,
    "high_missing_threshold": 0.6,
    "datetime_features": true,
    "datetime_parts": ["year", "month", "day", "dayofweek", "is_weekend"],
    "leakage_suspects": "drop"
  },
  "preprocessing": {
    "numeric_imputation": "auto",
    "categorical_imputation": "auto",
    "missing_indicators": "auto",
    "outliers": "auto",
    "skew_transform": "none",
    "scaling": "auto",
    "encoding": "auto",
    "max_onehot_levels": 15,
    "feature_selection": { "method": "none", "keep_percent": 80 },
    "pca": { "enabled": false, "variance": 0.95 },
    "imbalance": "auto",
    "target_transform": "none"
  },
  "column_overrides": {
    "TotalCharges": { "type": "numeric", "imputation": "median" },
    "SeniorCitizen": { "type": "categorical", "encoding": "onehot" }
  },
  "algorithms": ["logistic_regression", "random_forest", "xgboost", "lightgbm"],
  "tuning": { "mode": "optuna", "budget_minutes": 10, "max_trials_per_algorithm": 50 },
  "evaluation": { "metric": "roc_auc", "cv_folds": 5, "test_size": 0.2 },
  "eda": { "bivariate": true, "max_columns": 30, "plot_sample_rows": 5000 },
  "explainability": { "enabled": true, "scope": "best", "local_samples": 5 },
  "output": { "report_formats": ["pdf", "html"], "include_cleaned_data": true, "include_eda_report": true, "models": "best" }
}
```

The minimal valid request is `{ "dataset_id": "...", "target": "Churn" }`. Every other field takes the `balanced` preset default.

## 15. Menu schema served by the API (excerpt)

`GET /api/v1/options/menu?dataset_id=<id>&target=Churn`
```json
{
  "task_type_detected": "binary",
  "presets": ["quick", "balanced", "thorough"],
  "preset_algorithms": { "quick": ["logistic_regression", "random_forest", "lightgbm"], "balanced": ["..."], "thorough": ["..."] },
  "saved_presets": [{ "id": "b1...", "name": "My churn setup" }],
  "columns": [
    { "name": "TotalCharges", "detected_type": "numeric", "missing_pct": 0.16, "skew": 0.96, "n_unique": 6530 },
    { "name": "Contract", "detected_type": "categorical", "missing_pct": 0.0, "n_unique": 3 }
  ],
  "sections": [
    {
      "key": "preprocessing",
      "title": "Preprocessing",
      "fields": [
        {
          "key": "preprocessing.numeric_imputation",
          "label": "Fill missing numbers with",
          "type": "select",
          "default": "auto",
          "recommended": "auto",
          "choices": [
            { "value": "auto", "label": "Auto (recommended)", "help": "Median if skewed (|skew| > 1), otherwise mean" },
            { "value": "median", "label": "Median", "help": "The middle value; outliers do not move it" },
            { "value": "knn", "label": "KNN imputer", "help": "Uses similar rows; slower", "disabled": false }
          ]
        },
        {
          "key": "preprocessing.target_transform",
          "label": "Transform the target",
          "type": "select",
          "default": "none",
          "choices": [{ "value": "log1p", "label": "log(1+y)", "disabled": true, "disabled_reason": "Only for regression" }]
        }
      ]
    }
  ]
}
```

## 16. Plan preview (`POST /api/v1/jobs/plan`, excerpt)

```json
{
  "task_type": "binary",
  "columns": [
    { "name": "customerID", "final_type": "dropped",
      "steps": [{ "action": "drop_column", "decided_by": "auto", "reason": "ID-like: unique for every row" }] },
    { "name": "TotalCharges", "final_type": "numeric",
      "steps": [
        { "action": "set_type", "decided_by": "user", "reason": "Column override: numeric", "detail": "numeric" },
        { "action": "impute", "decided_by": "user", "reason": "Column override: median", "detail": "median" }
      ] }
  ],
  "pipelines": {
    "logistic_regression": ["scaling=standard", "imbalance=none", "feature_selection=none", "pca=off", "logistic_regression"],
    "lightgbm": ["scaling=none", "imbalance=none", "feature_selection=none", "pca=off", "lightgbm"]
  },
  "warnings": [],
  "errors": []
}
```

## 17. Extending the menu

**Add an algorithm:** one plugin file (WALKTHROUGH.md, "How to add a new algorithm").

**Add a processing option:** add one file to `core/processing/steps/` (or one entry to an existing file there). After a restart it appears in `/options/menu` and in the per-column table, validation accepts it, and the pipeline uses it. `tests/unit/core/test_processing.py` runs the example below as such a file.

```python
# src/automl_forge/core/processing/steps/quantile.py
from sklearn.preprocessing import QuantileTransformer

from automl_forge.core.processing.registry import ALL_TASKS, ProcessingOption, register

register(
    ProcessingOption(
        step="scaling",  # which menu field it belongs to
        value="quantile",  # what the API accepts
        label="Quantile (normal)",
        help="Maps each number to a normal curve; outliers matter less",
        applies_to=("numeric",),
        task_types=ALL_TASKS,
        build=lambda params, seed: QuantileTransformer(
            output_distribution="normal", random_state=seed
        ),
    )
)
```

A step file must not import `core/schemas.py`: the schemas read their choices from this registry. A new *field* (not a new choice for an existing one) still needs a line in `core/schemas.py`.

After adding an option, update this file's table, add a test (TESTING.md §5.6) and add a CHANGELOG entry.
