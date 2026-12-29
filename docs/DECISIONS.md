# Architecture Decision Records — AutoML Forge

Format: **Context → Decision → Alternatives → Consequences.** Status: Proposed / Accepted / Superseded.
Add an ADR whenever a decision is hard to reverse or would surprise a new contributor. Other docs refer to these by number.

| ADR | Title |
|---|---|
| 001 | Tabular data only for v1 |
| 002 | Prefect 3 instead of Airflow |
| 003 | scikit-learn Pipeline as the single source of preprocessing truth |
| 004 | Rule-based deterministic agents (LLM optional) |
| 005 | Optuna for tuning |
| 006 | MLflow for tracking and registry (aliases) |
| 007 | MinIO (S3 API) for files, PostgreSQL for metadata |
| 008 | Streamlit for the dashboard |
| 009 | Code-defined plugins and options only — no user code |
| 010 | Polling for job progress |
| 011 | joblib pipelines as the export format |
| 012 | Docker Compose on a single VM, not Kubernetes |
| 013 | Hold-out test set + CV on train |
| 014 | Default metrics per task |
| 015 | Python 3.11 + pinned dependencies |
| 016 | Menu Card: "Auto" by default, user choices win, everything audited |
| 017 | Outliers are capped, rows are never removed |
| 018 | Backend-driven menu schema |
| 019 | Build and test each stage standalone before orchestration |
| 020 | Plan preview on a sample, real plan on all rows |
| 021 | EDA is descriptive only |

---

## ADR-001 · Tabular data only (classification + regression) for v1
**Status:** Accepted
**Context:** ~13-week timeline; depth matters more than breadth.
**Decision:** Binary, multiclass and regression on tabular data only. Free-text columns are dropped (audited).
**Alternatives:** Images/NLP/time-series, each needing different preprocessing, models and evaluation.
**Consequences:** A deep, well-tested pipeline; other modalities are future work.

## ADR-002 · Prefect 3 instead of Airflow
**Status:** Accepted
**Context:** Every user job is an on-demand, parameterised run with dynamic fan-out (one task per selected algorithm). Development is on Windows.
**Decision:** Prefect 3 server + process worker; the API calls `run_deployment()`.
**Alternatives:**
- Airflow: built for scheduled DAGs, heavier dynamic mapping, no native Windows support, more containers.
- Celery: no UI; retries and state handling would have to be built.

**Consequences:** Pythonic flows, native `.map()`, built-in UI, retries, cancellation. Airflow experience is still shown in other portfolio projects.

## ADR-003 · scikit-learn `Pipeline` as the single source of preprocessing truth
**Status:** Accepted
**Context:** Data leakage is the most common silent AutoML bug.
**Decision:** Every stateful transformation lives inside the per-model pipeline (imblearn `Pipeline` when resampling; `TransformedTargetRegressor` for target transforms). Pre-split cleaning is stateless only.
**Consequences:** CV is leakage-free by construction; the export is one object; inference parity is guaranteed.

## ADR-004 · Rule-based deterministic agents (LLM optional)
**Status:** Accepted
**Decision:** Core agents follow documented rules and the user's Menu Card. The Insight Agent (bonus B1) only writes summaries from aggregates and is off by default.
**Alternatives:** LLM-driven cleaning/feature decisions: non-deterministic, hard to test, privacy risk.
**Consequences:** Reproducible, testable, explainable.

## ADR-005 · Optuna for hyperparameter tuning
**Status:** Accepted
**Decision:** TPE sampler + MedianPruner with a per-algorithm timeout; `defaults_only` mode available.
**Alternatives:** Grid search (wasteful), random search (no pruning), Hyperopt (less active), Ray Tune (heavy).
**Consequences:** Good results within a budget; search spaces live in plugins.

## ADR-006 · MLflow for tracking and model registry
**Status:** Accepted
**Decision:**
- Self-hosted MLflow (Postgres backend, MinIO artifacts).
- Experiment per job, nested run per trial.
- Best model registered as `job-<id>-best` with **alias `champion`** (model stages are deprecated in MLflow 2.9+).

**Consequences:** Industry-standard tooling; serving loads `models:/job-<id>-best@champion`.

## ADR-007 · MinIO (S3 API) for files, PostgreSQL for metadata
**Status:** Accepted
**Decision:** Large files never go in the DB. boto3 against an S3 API, so AWS S3 or GCS interop is a configuration change.
**Consequences:** Presigned downloads take load off the API; one more container locally.
**Update (2026-12):** MinIO no longer publishes `minio/minio` or `minio/mc` on Docker Hub. The stack uses `chainguard/minio` (third-party build of the same server) and copies `mc` from `chainguard/minio-client`. Before a cloud deploy, re-check for an official image or switch to managed S3 (only `S3_*` variables change).

## ADR-008 · Streamlit for the dashboard
**Status:** Accepted
**Context:** One developer; ML is the core of the project, the UI is not.
**Decision:** Streamlit multipage app that talks only to the REST API and renders the Menu Card from its schema (ADR-018).
**Alternatives:** React + TypeScript: better UX control, roughly double the work.
**Consequences:** Fast to build; the API is UI-agnostic, so React could replace Streamlit later.

## ADR-009 · Code-defined plugins and options only — no user code
**Status:** Accepted
**Decision:** Algorithms and processing options are server-side registry classes. Users pick them from the Menu Card. No uploaded code, formulas or raw hyperparameters in v1.
**Consequences:** Extensible for developers; no remote-code-execution surface for users (SECURITYCHECK.md S-MENU-3).

## ADR-010 · Polling for job progress instead of WebSockets/SSE
**Status:** Accepted
**Context:** Streamlit's rerun model makes WebSockets awkward; second-level freshness is enough.
**Decision:** Poll `GET /jobs/{id}/status` every 2 s (cheap, indexed reads).
**Consequences:** Simple and robust; SSE could be added for a React UI later.

## ADR-011 · joblib pipelines as the export format (ONNX later)
**Status:** Accepted
**Decision:** Export `best_pipeline.joblib` with pinned requirements. Serving uses MLflow's sklearn flavour.
**Alternatives:** ONNX: portable, but conversion fails for some steps (TargetEncoder, imblearn samplers, custom cappers).
**Consequences:** Works for every Menu Card combination. Users are warned that joblib files execute code (S-OUT-4).

## ADR-012 · Docker Compose on a single VM, not Kubernetes
**Status:** Accepted
**Decision:** Compose for local, CI and demo. Stateless api/ui/worker allow a later move to K8s.
**Consequences:** Low cost and complexity; scale with `--scale worker=N`.

## ADR-013 · Hold-out test set + cross-validation on train
**Status:** Accepted
**Decision:** Tune with CV on the training split; report final scores once on the untouched test split.
**Consequences:** Honest estimates; the leaderboard shows CV and test side by side, so overfitting is visible.

## ADR-014 · Default metrics per task
**Status:** Accepted
**Decision:** Binary → ROC AUC (robust to imbalance); multiclass → F1 macro; regression → RMSE. All changeable in the Menu Card.

## ADR-015 · Python 3.11 + pinned dependencies
**Status:** Accepted
**Decision:** Python 3.11 everywhere (best wheel support for LightGBM, XGBoost, SHAP, WeasyPrint). Pins in `requirements/*.txt`; upgrades through Dependabot PRs. Version families are in ARCHITECTURE.md §13.

## ADR-016 · Menu Card: "Auto" by default, user choices win, everything audited
**Status:** Accepted
**Context:** Users want control over processing and algorithms, but beginners need sensible defaults.
**Decision:**
- Every option has an `auto` choice or a safe default.
- Precedence: column override > explicit global choice > auto rule.
- Every resulting action is audited with `decided_by` = `user` / `auto` / `system`.

**Alternatives:** Fully automatic (no control) or fully manual (too hard for beginners).
**Consequences:** One flow works for both personas. The audit log shows who decided what. Precedence and validation need thorough tests (TESTING.md §5.6).

## ADR-017 · Outliers are capped, rows are never removed
**Status:** Accepted
**Context:** Removing outlier rows can't be done at inference time. Done before the split, it also changes the test set and inflates scores.
**Decision:** Outlier handling = capping (IQR or z-score) as a fitted transformer inside the pipeline. Under `auto`, it applies only to scale-sensitive models.
**Consequences:** Train and inference treat data the same; trees aren't distorted needlessly.

## ADR-018 · Backend-driven menu schema
**Status:** Accepted
**Decision:** The UI renders the Menu Card from `GET /options/menu`, which is built from the algorithm, metric and processing-option registries plus presets and the light profile.
**Alternatives:** Hard-coding options in Streamlit duplicates the lists and drifts from the backend.
**Consequences:** Adding a plugin or option needs no UI change. Validation and UI can't disagree.

## ADR-019 · Build and test each stage standalone before orchestration
**Status:** Accepted
**Context:** Debugging ML logic inside a distributed orchestrator is slow.
**Decision:** Phases 7–17 build each agent as pure `core/` code, chained by `scripts/run_local_pipeline.py`. Phase 18 wires all stages into the Prefect DAG at once.
**Consequences:** Fast unit-by-unit development and tests. The flow is a thin wrapper; the local runner stays as a debugging tool.

## ADR-020 · Plan preview on a sample, real plan on all rows
**Status:** Accepted; changed in Phase 10
**Context:** Users want to see decisions before spending compute. Exact decisions need training-split statistics (leakage rule).
**Decision:** `POST /jobs/plan` runs the real Cleaner, Splitter and Preprocessor on at most 50,000 rows. The job runs the **same code** on all rows and stores `jobs.resolved_plan`. (The first version resolved the preview from the stored light profile, which would have been a second implementation.)
**Consequences:** A preview takes seconds instead of being instant. Up to 50,000 rows it is the real plan; above that, borderline auto decisions may differ slightly. The real plan is always shown in Results → Plan & Pipelines.

## ADR-021 · EDA is descriptive only
**Status:** Accepted
**Context:** EDA is most useful on the whole dataset, including feature-vs-target views. Using those whole-dataset target statistics for automatic decisions would leak test information into training.
**Decision:** The `profile` stage computes full EDA (AGENTS.md §3) for people to read. No automatic decision reads EDA results. Decisions involving the target (leakage suspects, auto rules) are made on the training split.
**Consequences:** Rich EDA without a leakage risk. Insights only *suggest* Menu Card options; the user decides.

---

## Template
```
## ADR-0XX · Title
**Status:** Proposed
**Context:**
**Decision:**
**Alternatives:**
**Consequences:**
```
