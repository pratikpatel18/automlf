# Walkthrough — AutoML Forge

- **Part A — User journey:** upload → Menu Card → results → ZIP. This doubles as the viva demo script.
- **Part B — Developer journey:** what the code does for the same job.
- **Part C — Extending and debugging.**

Example: **Telco Customer Churn** (7,043 rows, 21 columns, target `Churn` = Yes/No).

---

## Part A — User journey

### Viva demo script (10 minutes)

Before the viva: `docker compose --profile serving up -d`, run `python -m scripts.seed_demo`, and start one
Telco job in advance (the `balanced` preset takes about 4 minutes) so the results are ready. Keep the
backup video open in another tab.

| Time | Show | Say |
|---|---|---|
| 0:00 | README, architecture diagram | "Tabular AutoML for people who don't code, without hiding the decisions it makes." |
| 0:45 | Log in, Datasets → Telco → EDA | Types found automatically, missing values, target balance, the key insights. |
| 2:00 | New Job → Menu Card | Everything on Auto; open one section and one column override to show control. |
| 3:00 | **Plan preview** | "Every column, every step and the reason, before any compute is spent." |
| 3:45 | Run a `quick` job, Job Progress | 10 stages live; Prefect retries and cancellation. |
| 5:00 | Results of the prepared job | Leaderboard vs the baseline, plots, SHAP, the audit log's `decided_by`. |
| 6:30 | Download ZIP, run `predict.py` | The inference kit runs outside the platform. |
| 7:30 | Deploy → `curl.exe` → Drift report | API key shown once; the same `predict.py` serves; shifted inputs are flagged. |
| 8:45 | `docs/BENCHMARKS.md`, test counts | Five datasets above their floors; ~650 unit + 126 integration tests; load test. |
| 9:30 | Questions | Have Part C (add CatBoost, add quantile scaling) ready to do live. |

Slides: [viva/slides.md](viva/slides.md) (Marp: `npx @marp-team/marp-cli docs/viva/slides.md --pptx`).

If anything fails live, switch to the backup video at the same step and say what went wrong.

Likely questions:
- *How do you stop leakage?* Every stateful step is fitted inside the scikit-learn pipeline on training folds only (ARCHITECTURE.md §6), and leakage tests block a merge.
- *Why was Wine Quality's floor lowered?* 1,177 duplicate rows: with them, copies of test rows sit in the training data, and scores look better than they are (BENCHMARKS.md).
- *What happens with a 1 GB file?* Upload is capped (`MAX_UPLOAD_MB`), the plan preview samples, and a job can set `data.sample_rows`.
- *Is the model server secure?* Keys are stored as SHA-256 only, every bad key gets the same 401, requests are rate-limited, and only Caddy is public in prod.

### Step 1 · Log in
Open `http://localhost:8501` and log in or register.

Sidebar:
- Datasets
- New Job
- Jobs
- Deployments
- Admin (admins only)

### Step 2 · Upload
**Datasets → Upload** → `sample_data/telco_churn.csv` → name "Telco Churn".

You see:
- Shape: 7,043 × 21
- Preview of the first 100 rows
- Schema table (dtype, missing, unique)

The light profile is computed during the upload. It powers the **Explore** tab: a quick EDA with an overview, histograms/bar charts and missing values, before any job. The Menu Card also uses it for recommendations.

### Step 3 · Fill in the Menu Card (New Job wizard, MENU_CARD.md §1)

| Wizard step | What you do / see |
|---|---|
| 1 Dataset & target | Pick "Telco Churn", target `Churn`. The system detects **binary**, with balance No 73% / Yes 27% (ratio 0.36) |
| 2 Preset | Keep **Balanced** |
| 3 Cleaning | All toggles on (defaults). `leakage_suspects = drop` |
| 4 Preprocessing | All `Auto`. Hovering a choice shows its help text |
| 5 Column overrides | Table of all 21 columns with detected types. Set `TotalCharges` → imputation **median**, and `SeniorCitizen` (detected boolean) → type **categorical**, encoding **onehot**. The preset label changes to **Custom** |
| 6 Algorithms | Pre-ticked: Logistic Regression, Random Forest, XGBoost, LightGBM. Badges show speed and interpretability; regression-only models are hidden |
| 7 Tuning & evaluation | Optuna, 10 min, 50 trials max · metric **ROC AUC** · 5 folds · test 20% |
| 8 EDA, explainability & output | EDA: feature-vs-target on, 30 columns, 5,000 plot rows · SHAP on best model, 5 local explanations · PDF + HTML · include cleaned data + EDA report · best model only |
| 9 Review plan | Calls `POST /jobs/plan` (below) |

**Review plan** shows, column by column:
```
customerID     → dropped        auto   ID-like: unique for every row
SeniorCitizen  → categorical    user   Column override (type), one-hot encoding (user)
TotalCharges   → numeric        auto   coerce: 99.8% parse as numbers
                                user   impute: median (column override)
                                auto   cap outliers: none (0% outliers)
                                auto   scale: StandardScaler for logistic_regression only
Contract       → categorical    auto   one-hot (3 levels ≤ 15)
…
Pipelines:
  logistic_regression: impute → standard_scaler → one-hot → LogisticRegression (class_weight none: ratio 0.36 ≥ 0.2)
  lightgbm:            impute → one-hot → LGBMClassifier
Warnings: none
```
Optionally click **Save as preset** ("My churn setup"). Then click **▶ Run AutoML**.

### Step 4 · Watch it run (Job Progress, refreshes every 2 s)
```
✅ load         0.4 s
✅ profile      4.8 s   21 columns profiled + EDA, 6 insights, 2 warnings
✅ clean        1.2 s   4 actions
✅ split        0.2 s   5,634 train / 1,409 test (stratified)
✅ preprocess   0.3 s   plan resolved (2 user decisions)
⏳ train        50%     Logistic Regression ✅ 0.842 · Random Forest ✅ 0.839
                        XGBoost ⏳ trial 18 (best 0.846) · LightGBM ⏳ trial 12
⬜ compare  ⬜ explain  ⬜ report  ⬜ package
```
A **Cancel** button is available until the job finishes.

### Step 5 · Explore results (Results page, 8 tabs)
1. **Overview:**
   - best model LightGBM, test ROC AUC 0.857 vs baseline 0.500
   - duration 9 m 41 s
   - Menu Card summary
   - warnings: none
2. **EDA:**
   - overview and per-column cards (histograms, box plots, top categories)
   - missing values: `TotalCharges` 0.16% missing
   - target: No 73% / Yes 27%
   - feature vs target: churn rate by `Contract` (month-to-month much higher), `tenure` box plot by class, Kruskal–Wallis / chi-square p-values
   - association ranking (mutual information): Contract, tenure, OnlineSecurity, TechSupport, InternetService …
   - correlations: `tenure` ↔ `TotalCharges` strongly correlated (multicollinearity note)
   - key insights, e.g. "`Contract` is strongly associated with `Churn` (Cramér's V 0.41)"
   - warnings: `customerID` ID-like, `TotalCharges` numeric stored as text
3. **Cleaning Log:** every decision with `decided_by`:

   | # | Stage | Action | Column | By | Reason |
   |---|---|---|---|---|---|
   | 1 | clean | set_type | SeniorCitizen | user | Column override: categorical |
   | 2 | clean | normalize_missing | TotalCharges | auto | 11 blank strings → missing |
   | 3 | clean | coerce_numeric | TotalCharges | auto | 99.8% parse as numbers |
   | 4 | clean | drop_column | customerID | auto | ID-like: unique for every row |
   | 5 | split | split | – | system | 5,634 / 1,409, stratified, seed 42 |
   | 6 | preprocess | impute | TotalCharges | user | Column override: median |
   | 7 | preprocess | encode_onehot | Contract | auto | 3 levels ≤ 15 |
   | 8 | preprocess | imbalance | – | auto | Ratio 0.36 ≥ 0.2 → no resampling |
   | … | | | | | |
4. **Plan & Pipelines:** the real `resolved_plan` (from the training split) and the steps of each algorithm's pipeline.
5. **Leaderboard:**
   - rank, CV mean ± std, test score
   - all binary metrics
   - fit time, latency, size, trials
   - baseline row
6. **Evaluation:** pick a model → confusion matrix, ROC, PR, calibration.
7. **Explainability:**
   - SHAP bar chart (top: Contract, tenure, MonthlyCharges, InternetService_Fiber optic)
   - beeswarm
   - 3 dependence plots
   - 5 individual explanations
8. **Downloads:** **Download ZIP** (SHA-256 shown), report PDF/HTML, **Deploy best model** button (Phase 23).

### Step 6 · Use the ZIP anywhere
```powershell
Expand-Archive automl_run_9a7e4f10.zip -DestinationPath run
cd run\inference
py -3.11 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python predict.py --input ..\data\cleaned_dataset.csv --output preds.csv
# or run it as an API
docker build -t churn-model . ; docker run -p 8080:8080 churn-model
```

### Step 7 · (Optional, Phase 23) Deploy
**Deploy best model** → endpoint + API key (shown once) → test with the curl snippet. The **Deployments** page shows the request count and a **Drift report** button.

---

## Part B — Developer journey (same job)

1. **Upload** — `routers/datasets.py` → `DatasetService.upload()`:
   - streaming validation
   - Parquet conversion
   - MinIO upload
   - `ProfilerAgent` light mode on ≤ 100k rows → `datasets.profile_summary`
2. **Menu** — `pages/2_New_Job.py` calls `GET /options/menu?dataset_id&target`. `MenuService` → `core/menu.build_menu_schema()` merges:
   - the algorithm, metric and processing-option registries
   - presets
   - the light profile (recommendations, disabled reasons)

   `components/menu_card.py` renders the sections generically.
3. **Plan preview** — `POST /jobs/plan` → `MenuService.preview_plan()` → `core/planning.resolve_plan(light_profile_stats, config, task_type, plugins)`. It returns per-column steps, pipelines, warnings and errors. Nothing is stored.
4. **Submit** — `POST /jobs` → `JobService.create_job()`:
   - fills defaults from the preset and validates V-01…V-16
   - inserts the `jobs` row (`queued`) and 10 `job_stages` rows (`pending`)
   - `orchestration/submit.py` → `run_deployment("automl-flow/default", parameters={"job_id": …}, timeout=0)`
   - returns `202`
5. **Flow** — the worker runs `orchestration/flows.py::automl_flow(job_id)`:
   - builds `JobContext`
   - creates MLflow experiment `job-<id>`
   - each stage task:
     ```python
     with stage(job_id, "preprocess"):               # pending→running→succeeded/failed + timings
         result = PreprocessorAgent().run(ctx, train_df=train_df, profile=profile)
         persist(job_id, result)                     # artifacts → MinIO, audit → cleaning_actions
         jobs_repo.set_resolved_plan(job_id, result.outputs["resolved_plan"])
     ```
6. **Train** — `train_algorithm.map(config.algorithms)` on a `ThreadPoolTaskRunner(max_workers=MAX_PARALLEL_TRAINERS)`. Each `TrainerAgent`:
   - gets a fresh pipeline from the factory
   - runs `tuning.run_study()`, then refits and evaluates on the test split
   - logs to MLflow, uploads `pipeline.joblib`
   - updates `model_runs` after every trial
7. **compare → explain → report → package** run in order. The Packager self-tests the ZIP, uploads it to `exports/` and writes the `exports` row.
8. **finalize:** job `succeeded`, `best_model_run_id`, `duration_seconds`.
9. **UI:**
   - polls `GET /jobs/{id}/status`
   - then loads `/leaderboard`, `/cleaning-log`, `/plan`, `/explainability`, `/evaluation/{alg}`
   - **Download** calls `/jobs/{id}/download`; the browser fetches the presigned MinIO URL directly

---

## Part C — Extending and debugging

### Add a new algorithm (viva demo, < 5 min)
```python
# src/automl_forge/core/registry/plugins/catboost_plugin.py
from catboost import CatBoostClassifier, CatBoostRegressor
from ..base import AlgorithmPlugin, ExplainerKind, TaskType, register

@register
class CatBoostPlugin(AlgorithmPlugin):
    key = "catboost"
    display_name = "CatBoost"
    task_types = {TaskType.BINARY, TaskType.MULTICLASS, TaskType.REGRESSION}
    speed = "medium"
    interpretability = "medium"
    needs_scaling = False
    supports_class_weight = True
    max_train_rows = None
    explainer = ExplainerKind.TREE

    def build(self, task, params, seed):
        cls = CatBoostRegressor if task is TaskType.REGRESSION else CatBoostClassifier
        return cls(random_seed=seed, verbose=0, **params)

    def default_params(self, task):
        return {"depth": 6, "learning_rate": 0.1, "iterations": 500}

    def search_space(self, trial, task):
        return {
            "depth": trial.suggest_int("depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "iterations": trial.suggest_int("iterations", 200, 1000, step=100),
        }
```
```powershell
# add catboost to requirements/base.txt, then rebuild
docker compose build api worker; docker compose up -d api worker
pytest tests/unit/core/test_registry.py      # plugin contract test picks it up automatically
```
Refresh **New Job**: "CatBoost" is in the algorithm menu. Then add it to MENU_CARD.md §8 and the CHANGELOG.

### Add a new processing option
See MENU_CARD.md §17 (example: a `quantile` scaling option).

### Debug a failed job
1. The Job Progress page shows the failed stage and its message.
2. `docker compose logs worker | Select-String <job_id>`
3. Prefect UI (:4200) → flow run → task logs and retries.
4. MLflow UI (:5000) → experiment `job-<id>` → failed run's error tag.
5. Re-run outside Docker:
   - `python -m automl_forge.orchestration.flows --job-id <id> --local`, or
   - `python scripts/run_local_pipeline.py --dataset sample_data/telco_churn.csv --config my_config.json`
