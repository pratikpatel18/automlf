# Changelog — AutoML Forge

All notable changes are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) · Versioning: [SemVer](https://semver.org/).

Every merged phase adds an entry under **[Unreleased]**. On release, that section is renamed with the version and date.
Types: `Added` · `Changed` · `Deprecated` · `Removed` · `Fixed` · `Security`

---

## [Unreleased]

### Removed
- Viva slides (`docs/viva/`): presentation material, not part of the project.

### Added
- Landing page: `site/index.html`, one static file plus two self-hosted fonts (no build step, no new dependency). The plan in the hero is live: each choice changes the log lines and the `config.yaml` excerpt further down. `tests/unit/test_site.py` runs the real cleaner, splitter and preprocessor on `telco_churn.csv` and fails when the log lines or benchmark scores on the page are out of date. `pages.yml` publishes `site/` to https://pratikpatel18.github.io/automlf/ on each change to it on `main`.
- Dashboard layout like the landing page: a grey desk with white ink-edged sheets, the yellow and pink sheet under them, much larger titles, and the menu along the top instead of a sidebar (a drawer on phones). On Results the decision log opens as the yellow sheet and Downloads as the pink one.
- Dashboard redesign: every page in the look of the landing page (`ui/style.css`, two self-hosted fonts, `components/markup.py`). The plan is one white sheet and the decision log one yellow sheet, both in plain words, with a "You" mark on whatever the user decided; the log marks where the test rows leave. Jobs are rows with their own buttons on Home and Jobs; deleting and replacing a key ask first in a dialog; an API error after a click is shown on the page. Option labels and help texts are plain English and come from `/options/menu`, which now also returns `preset_algorithms` and a `help` per field; plan steps carry a `detail` (which filler, cap or type). Works from 375 px up and by keyboard. The API keys, `config` and results files are unchanged.
- Dashboard polish: a calm light theme (`.streamlit/config.toml`, one ink-blue accent; Streamlit's rainbow strip and its own Deploy button hidden), readable algorithm and metric names from `/algorithms` and `/metrics` (`Logistic Regression`, `ROC AUC`), a leaderboard with readable headers and 4-decimal scores, readable dataset labels and schema headers, and the "Eda" heading fixed.
- Export ZIP: `notebook.ipynb`, a fixed template that reads the ZIP's own files: data, cleaning log, leaderboard, test scores, plots, the trained pipeline, retraining it on the same split, and predicting new rows; works for any dataset and task. Left out when `output.include_cleaned_data` is off.

- Phase 24 (part 4) — Container hardening and fixes. S-INF-3: all services `no-new-privileges`, capabilities dropped, read-only root for `api`/`ui`/`serve`/`mlflow` (memory-backed `/tmp` and home). S-INF-4: every image pinned by digest (Dependabot covers Dockerfiles and compose), `setuptools`/`wheel` upgraded in each image, trivy passes on all five images with a commented `.trivyignore`; CI now scans `serve` and `mlflow` too. S-INF-5: `backup.sh` can write a gpg-encrypted archive for off-VM copies. Fixed: a Prefect import failure in `POST /jobs` left the job stuck as `queued` (found when the home folder was read-only); `.env.example`'s demo password failed the 10-character policy, so the README demo login never worked (found by the fresh-clone test). Cloud is prepared, not deployed.

- Phase 24 (part 3) — Release material: README screenshots (`scripts/screenshots.py`), architecture diagram, benchmark and load-test results, timed viva script and Marp slides (`docs/viva/slides.md`); CHANGELOG ordered newest first; `release.yml` publishes the whole Unreleased section. The `ui` image was rebuilt (the running one predated the Deployments and Admin pages).

- Phase 24 (part 2) — Verification and fixes. Local prod rehearsal (Caddy with `*.localhost` names) and a 20-user load test, both passing; see TODO. Fixed: the Caddyfile did not parse (one-line site blocks), so HTTPS would never have started; the prod override now sets `SERVE_PUBLIC_URL`, `S3_PUBLIC_ENDPOINT_URL` and `CORS_ORIGINS` from the domain names, so deploy links and downloads are not left on the dev addresses; plan preview under load went from 13 s to 0.57 s p50 (date detection now rejects columns without digits and checks 20 values before parsing all). The `api` and `worker` images were rebuilt: the running ones predated Phases 22–23.

- Phase 24 (part 1) — Release prep: `scripts/benchmark.py` (the `balanced` preset on the five sample datasets, one process each, results kept in `runs/benchmark/results.json` so `--only` refreshes one row) → `docs/BENCHMARKS.md`, all five at or above their floor; golden test `tests/golden/test_floors.py` (`slow`). Wine Quality runs with 3 CV folds (class 9 has 5 rows) and its floor is 0.27, not 0.35: the planned floor counted 1,177 duplicate rows that the cleaner removes. Flow CLI gains `--budget`, `--metric`, `--cv-folds`. `release.yml` (GHCR images + GitHub release), `Caddyfile`, `docker-compose.prod.yml` (only Caddy publishes ports, MLflow and Prefect on loopback, `--proxy-headers` so rate limits and audit rows see the client IP), `scripts/backup.sh` (pg_dump of both databases + MinIO mirror, 7 daily / 4 weekly), `tests/load/locustfile.py`. Not verified: `release.yml` never ran, the prod override never started, locust never ran, the `serve` image build was interrupted.

- Phase 23 — Deployment: model server + drift. `automl_forge/serve` (FastAPI on :8100): `POST /v1/predict/{id}` with `X-API-Key`, model loaded from the MLflow registry (`models:/job-<id>-best@champion`) and kept in an LRU cache, the feature schema read from the job's export ZIP, rows cleaned by the very `predict.py` that ships in the ZIP (no train/serve skew); max 1,000 rows, missing columns become NaN with one warning, unknown columns are ignored, wrong types are a 422 naming row and column; one 401 for unknown id, wrong key, paused and deleted; every prediction is logged (`prediction_logs`) and counted. `POST /jobs/{id}/deploy` (key shown once, only its SHA-256 is stored), list/get/pause/resume/rotate-key/delete, `GET /deployments/{id}/drift` (the API asks the server over an internal key; Evidently compares a 2,000-row sample of the training data with the last N days of logged inputs; the HTML report is presigned). Dashboard: Deploy button on Results, `6_Deployments.py`. `docker/serve/Dockerfile`, `requirements/serve.txt`, compose service `serve` (profile `serving`). Bug found by the tests and fixed: the champion alias lookup used the environment's MLflow URI instead of the tracker's. Not verified: the `serve` image build, `curl.exe`, the drift report in a browser; one server process only (the model cache is per process).

- Phase 22 — Security hardening + admin: security headers (nosniff, DENY, no-referrer, HSTS in prod) and CORS limited to `CORS_ORIGINS` (a `*` is ignored); limits are now per user (default 300/min, uploads 20/h, auth stays per IP, a forged token counts against the IP); Admin API (`/admin/users`, `PATCH /admin/users/{id}`, `/admin/jobs`, `/admin/stats`, no self lock-out, audited) and the `7_Admin.py` page; `scripts/cleanup_storage.py` (soft-deleted datasets kept their files forever; now objects, rows and MLflow experiments are removed, audit events kept 180 d, prediction logs 30 d, tokens 7 d); `preset_save` audit event; pickle warning in the model card and a privacy note in the report; `security.yml`, Dependabot, actions pinned to commit SHAs. Dependencies: prefect 3.4→3.6.29, weasyprint 62→70 (the pydyf pin is gone), lightgbm 4.5→4.6; bandit is clean. NOT fixed: starlette, pyarrow, orjson, pillow/streamlit advisories (reasons in SECURITYCHECK.md §5; the first three are ignored by id in CI). Tests: route-table audit (every route needs a token; admin routes 403), headers, CORS, limits, cleanup, static guards. Not verified: the workflows on GitHub, the rebuilt Docker images with the new dependency versions, OWASP ZAP.

- Phase 21 — Dashboard II (Streamlit): Jobs page (history, status filter, rerun, cancel, delete behind a checkbox), Job Progress (stage table, per-model trials, Cancel, fragment refreshing every 2 s, outcome message), Results with the 8 sections (Overview, EDA, Cleaning log, Plan & pipelines, Leaderboard, Evaluation, Explainability, Downloads). New `components/{stage_tracker,leaderboard,plots}.py`, `eda_view.render_full`, `plan_view.render_resolved`, `session.cached/go`. Results are memoised per browser session (not `st.cache_data`, which would be shared between users and skip the ownership check). Download links are requested on click only, because each call is audited and counted; an expired link is replaced by a hint. Tests: 27 unit (fake API) + 3 on a real run (all 8 sections, real presigned ZIP, cancel, second user sees nothing). Found by tests: a conditional expression with `st.info`/`show_error` was auto-displayed by Streamlit and crashed the Downloads page. Walked in headless Chrome against compose; the first attempt left a 4-model job queued ahead of the demo job (single worker). E2E 2 (House Prices, `log1p` + override in the cleaning log) added afterwards; the leaderboard baseline row no longer shows `None` in the rank column. Not done: recorded video, non-technical user test.

- Phase 20 — Dashboard I (Streamlit): `ui/api_client.py` (bearer token, one refresh-and-retry, `ApiError` with the rule list), `ui/session.py`, Home (sign in / create account), Datasets page (upload, preview, schema, Explore tab drawing the light profile, delete), New Job page = the Menu Card wizard in nine steps rendered from `/options/menu` (`components/menu_card.py`, `column_overrides.py`, `plan_view.py`, `eda_view.py`). The page sends only the options the user changed (the server fills the rest from the preset), Run stays locked until the current choices have a checked plan, and the choices can be saved as a preset. UI image `docker/ui/Dockerfile` and compose service `ui` on :8501 (no ML dependencies). Found by tests: an untouched Menu Card was dropping the default empty-string missing token, and a wrong password was reported as an ended session. Checked in a real browser (headless Chrome): class balance now reads "No 73%, Yes 27%", internal warning codes such as `id_like` are hidden (W-xx codes stay), and Review & run says why Run is locked.
- Phase 19 — Jobs, results & download API: `POST /jobs` (V-01…V-15 via the real plan preview, V-16 quota, 10 stage rows, queue through Prefect; a queue failure removes the job and returns 503), list/get/status/cancel/rerun/delete, results (profile, eda, cleaning-log, plan, leaderboard, evaluation, explainability, report, artifacts) and `GET /jobs/{id}/download` (presigned, `export_download` audit event, download counter). Results come from the files the worker stored; storage keys are never returned.
- Phase 18 — Prefect orchestration: `orchestration/tasks.py` (one task per stage, `stage()` writes `job_stages`, `RunState`, cancel + global deadline), `orchestration/flows.py` (`automl-flow`: 10 stages, concurrent `train_task.map` on a `ThreadPoolTaskRunner` sized by `MAX_PARALLEL_TRAINERS`, outcome rules, `--local` mode), `orchestration/store.py` (`DbStore` → Postgres + MinIO, in-memory `Store` for local mode), `deploy.py` (work pool `automl-pool` + deployment `automl-flow/default`), `submit.py`, worker container now runs a Prefect process worker. I/O retries (2×, 10 s / 30 s) on dataset fetch, uploads and the export upload; ML errors are never retried. Fixed a thread race in the processing-option registry that parallel trainers exposed. Found by running the real worker container: WeasyPrint 62 breaks with pydyf >= 0.11 (pinned `pydyf<0.11`), and any PDF-engine failure is now a warning plus a `system` audit entry instead of a failed report stage; the report no longer lists an evaluator warning twice. Verified cancel through the worker container (tuned 4-algorithm job cancelled in ~6 s, later stages skipped) and `--local` CLI (test added).
- Phase 17 — Packager: `core/agents/packager.py` + `templates/inference/` (`predict.py`, `app.py`, `Dockerfile`). ZIP layout of ARCHITECTURE.md §7 shaped by `output.*`, `config.yaml`, `feature_schema.json` (raw vs model columns, cleaning recipe, classes), pinned `requirements.txt`, README with the joblib trust warning, vendored `automl_forge` modules the pickle needs, subprocess self-test, SHA-256, formula-escaped cleaned CSV. Local runner v7: upload file → ZIP (`--no-package`, `--all-models`, `--no-cleaned-data`), also writes `eda_report.html`.
- Phase 16 — Reporter: `core/agents/reporter.py` + `templates/report.html.j2` (summary, Menu Card choices, data profile, cleaning & preprocessing log with the resolved plan, leaderboard, evaluation, explainability, warnings, reproducibility; autoescaped, self-contained with embedded PNG charts), WeasyPrint PDF (a missing GTK runtime is reported with a `system` audit entry, never raised), `model_card.md.j2`, `output.report_formats` honoured, `--report-formats` in the local runner (v6).
- Phase 15 — Explainer: `core/agents/explainer.py` (SHAP TREE / LINEAR / KERNEL by plugin, transformed feature names, `scope` best/top3, `local_samples` waterfalls, `enabled`, W-02 PCA warning, 120 s timeout or error → permutation importance on original columns + `system` audit entry; `shap_values.npz`, `top_features.json`, global bar, beeswarm, dependence and local plots), `bar` and coloured-scatter kinds in `core/plots.py`, `--explain` in the local runner (v5).
- Phase 14 — Evaluator: `core/agents/evaluator.py` (ranking by CV score, direction-aware, ties by lower CV std then faster inference, dummy baseline, overfit-gap and weak-signal warnings, `leaderboard.csv|json`), `core/plots.py` (confusion matrix, ROC, PR, calibration; predicted vs actual, residual histogram, residuals vs predicted; Plotly JSON + PNG), local runner v4 prints the leaderboard and picks the MLflow champion from it.
- Phase 13 — MLflow tracking: `tracking/mlflow_client.py` `Tracker` (experiment `job-<id>`, parent run per algorithm, nested run per trial, `log_model` with signature + input example, `register_champion` → `job-<id>-best@champion`), graceful degradation when MLflow is down, `--mlflow-uri` in the local runner.
- Phase 12 — Optuna tuning: `core/tuning.py` (trial 0 = defaults, TPE + MedianPruner on fold-level scores, timeout that covers trial 0 and aborts the trial in flight, `max_trials`, cancel, `defaults_only`, failed-trial isolation), budget formula `per_algorithm_timeout`, `TuningSpec` hook in `train_algorithm`, `--tune` in the local runner.
- Phase 11 — Trainer: `train_algorithm` (stratified `max_train_rows` sampling, label encoding, CV with fresh clones, default-params trial, refit, test evaluation with all metrics, latency, size, `pipeline.joblib`), failed-result isolation, local runner v3 (real registry plugins, `results.json`), random-labels leakage test.
- Phase 10 — Menu Card API: `JobConfig` (preset default filling, `extra=forbid`), `core/menu.py` menu schema built from the config models (choices, defaults, recommendations from the light profile, disabled reasons), `core/jobplan.py` plan preview (V-01…V-15, W-01…W-06), `GET /options/menu`, `POST /jobs/plan`, `/presets` CRUD with per-user unique names.
- Phase 9 — algorithm plugin registry (`@register`, auto-discovery, 14 plugins with default params and Optuna search spaces), metric registry (17 metrics, directions, defaults, `decision_function` fallback for AUC), V-04/V-05 (`validate_selection`), `GET /algorithms`, `GET /metrics`.
- Phase 8 — Splitter (stratified/shuffled hold-out, V-03, leakage suspects from training rows only, drop/warn), processing-option registry (32 options, one module per step), `Winsorizer`/`ZScoreCapper`/`BooleanMapper`, `PreprocessingOptions`, plan resolver (override > global > auto, V-06…V-11, W-01/02/06, audit entries), pipeline factory (imblearn pipeline when resampling, `TransformedTargetRegressor` for target transforms), Preprocessor agent, blocking leakage suite (TESTING §5.4 tests 1-5, own CI step), local runner v2.
- Phase 7 — Cleaner agent: the 10 actions of AGENTS.md §4 driven by `CleaningOptions`, column-type overrides that protect a column from the drop rules (`keep_column` audit entry), fixpoint passes so cleaning is idempotent, datetime parts, formula-escaped `cleaned.csv`, `audit.json`, `scripts/run_local_pipeline.py` (load → profile → clean). `AgentResult`/`JobContext` contracts.
- Phase 6 — task-type suggestion and V-03, warnings (missing, constant, ID-like, text, imbalance, leakage hint), EDA parts 4–6 and 8 (target, feature-vs-target statistics, mutual-information ranking, rule-based insights), autoescaped `eda_report.html`, `GET /datasets/{id}/target-suggestion`.
- Phase 5 — profiler: 7 type rules, numeric/categorical/datetime statistics, dataset facts (`profile()`; the light profile now includes inferred types and placeholder tokens count as missing), EDA parts 1–3 and 7 as Plotly specs (`core/eda`: overview, univariate, missingness, correlations).
- Phase 4 — datasets: streaming upload with body-size cap, extension + magic-byte checks, safe CSV/XLSX/Parquet readers (row/column limits, zip-bomb, macro, external-link and XML-entity rejection), Parquet conversion, light profile, `/datasets` list/get/preview/delete (soft), duplicate-upload flag, ingestion agent, demo datasets + `download_datasets.py` / `seed_demo.py`.
- Phase 3 — authentication: bcrypt (cost 12) + password policy, JWT access tokens, rotating refresh tokens with reuse detection, 5-failure lockout, login audit events, slowapi rate limit on auth routes, `current_user` / `admin_user` dependencies. `SECRET_KEY` must be ≥ 48 chars in prod.
- Phase 2 — settings with prod placeholder check, structlog JSON + redaction, enums and state machines, 13 SQLAlchemy models + Alembic migration `0001`, owner-scoped repositories, S3 wrapper, request-ID middleware, problem+json errors, `/ready`, `integration.yml`.
- Phase 1 — Docker Compose stack (Postgres, MinIO, MLflow, Prefect, API, placeholder worker), `/health`.
- Phase 0 — project skeleton, pre-commit, CI lint + test.

### Changed
- Phase 4 — encoding detection is UTF-8 else cp1252 instead of charset-normalizer (it guessed wrong code pages on short samples; dependency dropped).
- Phase 1 — MinIO images switched to `chainguard/minio` + `mc` copied from `chainguard/minio-client`; MLflow image pins `sqlalchemy<2.1` (2.1 breaks MLflow 2.17).

### Fixed
- **Exported and deployed models gave wrong predictions without an error for some columns.** `predict.py` now reads new rows exactly like training did. Affected were: a 0/1 column set to Categorical (accuracy 0.93 fell to 0.49 in a test), a category called "None", day-first dates and dates with a time zone, codes such as `00501`, numbers with a placeholder such as `?`, headers with spaces and files separated by `;`. A value that is not the number or date its column needs now gives a warning. **Models exported or deployed before this keep the old behaviour: run those jobs again.**
- A table with a date column and a column named like one of its parts (`joined` and `joined_month`) crashed the job. Its own column now stays.
- `predict.py` could not read CSV files saved by an older Excel (cp1252), although the upload accepts them, and took the wrong separator when the header had many commas.
- `predict.py` crashed on the ZIP's own `cleaned_dataset.csv` when the table had a date column. The Docker commands of WALKTHROUGH.md step 6 now match the ZIP's `Dockerfile`.
- With `missing_indicators = on`, prediction failed when a column without gaps in training had one later.
- A job whose number target held a placeholder such as `?` failed at the `package` stage.
- A new processing option is one file, as documented: the allowed values, the menu and the plan now come from the registry. The quantile example of MENU_CARD.md §17 is run by a test.
- A job no longer stays `running` for ever when its worker dies. The flow holds a Postgres advisory lock while it works; whoever reads the jobs next and finds the lock free marks the job `failed`. A queued job is cancelled at once, and a job cancelled or deleted in the queue is not started later.
- Requests sent at the same moment could pass the limit on active jobs (V-16).
- `data.sample_rows` is a stratified sample in the job too, not only in the preview, and a rare class keeps at least 20 rows. The preview no longer refuses a valid job because its own sample of a big dataset held too few rows of a class.
- The live best score stayed at the first trial for metrics where lower is better.
- The ZIP's `requirements.txt` names the library of every model, also of a plugin added later. Before, only XGBoost, LightGBM and imbalanced-learn were known, and the ZIP of any other library failed on another computer.
- Models trained with SMOTE or undersampling (automatic on imbalanced data for XGBoost, KNN and others) got no SHAP explanations, only the permutation fallback.
- The plan preview called every date column the "target"; it says Date now.
- Columns that the default setting drops as leakage are logged as decided by `auto`, not `user`.
- Deleting a job also removes its drift reports and MLflow's copy of its models. The new compose service `cleanup` runs `scripts/cleanup_storage.py` daily; before, nothing did, so deleted datasets and old prediction logs stayed.
- An exported `config.yaml` can be run again: `python -m automl_forge.orchestration.flows --local data.csv --config config.yaml`. The `--local` command also runs outside Docker now; it stopped at the Prefect address in `.env`, which exists only inside Docker.
- The API could drop a request while a job started on a small laptop: uvicorn kills one of several processes when it does not answer for 5 seconds. `docker-compose.yml` now runs one process, which also saves about 280 MB; production keeps two.
- CI enforces the coverage floors (80% overall, 90% for `core/`); the limit was 0. The integration tests remove what they store in MinIO and MLflow.

### Security
- Brotli-compressed Parquet uploads are refused: pyarrow 17 has a critical bug in its Brotli decoder (CVE-2026-111497). Snappy, gzip, zstd and uncompressed files work as before.
- MLflow, Prefect, MinIO and the API answer on `127.0.0.1` only. MLflow and Prefect have no login.
- Behind Caddy the sign-in limit counts every visitor of the dashboard separately (`BEHIND_PROXY` in `docker-compose.prod.yml`); before, all of them shared one limit.
- `output.include_cleaned_data = false` also leaves out the EDA report, whose charts hold rows. New warning W-07 names the models that keep training rows themselves. MLflow no longer gets an input example (five rows of the data).

### Upgrading
- Rebuild everything together with `docker compose --profile serving up -d --build`. An old worker holds no lock, so the new API would mark its running jobs as `failed`; without the profile the model server keeps its old code.
- Run old jobs again: models exported or deployed before keep the old reading of new rows.
- The first run of `cleanup` removes for good what was deleted in the app before.

### Fixed (docs)
- STRUCTURE.md lists the files that exist; TESTING.md describes the tests as they are; ports, cancelling, retries, the ZIP layout and the rate limit of `/jobs/plan` match the code.
- README.md: what to install, the first job, and how to stop, start and update. DEPLOYMENT.md: the stop and update commands include the model server.
- WALKTHROUGH.md: the CatBoost example works (it had no `description`, so the app would not have started) and a test runs it; Part B names the functions that exist.
- The plan preview is described as it is: the real pipeline steps on at most 50,000 rows, not the stored light profile (ADR-020).
- XGBoost `supports_class_weight` = no (bool can't express "binary only"); auto imbalance gives it SMOTE.
- Datetime type rule no longer claims numeric-as-text columns (years, codes).
- `passlib[bcrypt]` → `bcrypt` directly (passlib unmaintained, breaks on bcrypt ≥ 4.1).
- Docker Desktop minimum raised to 8 GB (worker limit alone is 6 GB).
- Phase 10 no longer re-adds skew/outlier % to the light profile (stored since Phase 5).
- Phase 16 notes WeasyPrint needs GTK3 on native Windows.

---

## [0.0.3] — 2026-12-16 (EDA)
### Added
- Full EDA in the `profile` stage: overview, univariate, missing-value patterns, target analysis, feature-vs-target plots with statistical tests, mutual-information ranking, correlations/multicollinearity, rule-based key insights (AGENTS.md §3).
- `eda.json`, `eda_report.html`, `GET /jobs/{id}/eda`, dataset **Explore** view, EDA tab in Results.
- Menu Card EDA options `eda.bivariate`, `eda.max_columns`, `eda.plot_sample_rows`; ADR-021 (EDA is descriptive only).
- Features D7–D12, FR-2.6, FR-4.8–FR-4.12, EDA tests.
### Changed
- `output.include_profile_html` → `output.include_eda_report`; ZIP `profiling_report.html` → `eda_report.html`; Results tab "Profile" → "EDA".
- Phases 5–6 now build the EDA engine (Phase 6: +1 day).

## [0.0.2] — 2026-12-16 (design revision)
### Added
- `MENU_CARD.md`: single source of truth for user options — presets, cleaning, preprocessing, column overrides, algorithms, tuning, evaluation, explainability, output, validation rules V-01…V-16, warnings W-01…W-06.
- Plan preview (`POST /jobs/plan`), menu schema (`GET /options/menu`), saved presets (`/presets`, `menu_presets` table).
- `datasets.profile_summary`, `jobs.preset`, `jobs.resolved_plan`, `jobs.warnings`, `cleaning_actions.decided_by`, `model_runs.sampled_rows`, `model_runs.best_cv_so_far`.
- Processing-option registry (`core/processing/`), plan resolver (`core/planning.py`), menu builder (`core/menu.py`), local pipeline runner.
- ADR-016 … ADR-020.
- Map of the 14-item project brief → phases (TODO.md).

### Changed
- Build plan reordered to follow the project brief: stages built and tested standalone (Phases 7–17), orchestration wired in Phase 18, Menu Card API in Phase 10, MVP at Phase 21. Insight Agent moved to bonus phase B1.
- `JobConfig` is now nested (`data`, `cleaning`, `preprocessing`, `column_overrides`, `algorithms`, `tuning`, `evaluation`, `explainability`, `output`).
- MLflow registry uses alias `champion` instead of deprecated stages.
- Leakage-suspect detection moved from cleaning to the Splitter (training rows only).
- Exports are kept until the job is deleted (no 30-day expiry).

### Fixed
- Cross-document inconsistencies: stage names, phase numbers, algorithm list (14 keys), profiler type-rule order, viva demo plugin (CatBoost, not the built-in Extra Trees), API validation example.

## [0.0.1] — 2026-12-16
### Added
- First documentation set (README, PROJECT_SPECS, ARCHITECTURE, AGENTS, WALKTHROUGH, STRUCTURE, DATABASE, API, FEATURES, DEPLOYMENT, SECURITYCHECK, TESTING, TODO, DECISIONS, CHANGELOG).

---

## Planned versions

| Version | Milestone | Phases |
|---|---|---|
| 0.1.0 | Infrastructure, foundations, auth | 0–3 |
| 0.2.0 | Datasets, profiling, cleaning | 4–7 |
| 0.3.0 | Preprocessing, registries, Menu Card API | 8–10 |
| 0.4.0 | Training, tuning, tracking | 11–13 |
| 0.5.0 | Evaluation, explainability, report, ZIP (local runner end-to-end) | 14–17 |
| 0.6.0 | Orchestrated jobs via API | 18–19 |
| 0.9.0-mvp | Dashboard: full demo | 20–21 |
| 0.10.0 | Security hardening + admin | 22 |
| 0.11.0 | Model serving + drift | 23 |
| 1.0.0 | Release, CI/CD, benchmarks, cloud demo | 24 |
| 1.1.0 | Insight Agent (bonus) | B1 |

<!--
Phase entry template:
### Added
- Phase NN — <summary>. (#PR)
### Changed
### Fixed
### Security
-->
