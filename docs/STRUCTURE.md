# Repository Structure — AutoML Forge

```
automlf/
├── README.md
├── LICENSE
├── .env.example                   # every variable from DEPLOYMENT.md §2, with placeholders
├── .gitignore                     # .env, .venv, __pycache__, mlruns, data dumps
├── .dockerignore
├── .pre-commit-config.yaml        # ruff, ruff-format, mypy, bandit, gitleaks, end-of-file-fixer
├── pyproject.toml                 # package metadata + ruff/mypy/pytest/coverage config
├── requirements/
│   ├── base.txt                   # pinned runtime deps (api + worker + core)
│   ├── ui.txt                     # streamlit, plotly, httpx
│   ├── serve.txt                  # model server, evidently
│   └── dev.txt                    # pytest, hypothesis, testcontainers, ruff, mypy, bandit, pip-audit
├── docker-compose.yml             # full stack (DEPLOYMENT.md §3)
├── docker-compose.override.yml    # dev: source mounts, hot reload
├── docker-compose.test.yml        # CI integration/e2e stack
├── docker-compose.prod.yml        # prod: caddy, no public internal ports, restart policies
├── Caddyfile                      # prod reverse proxy (DEPLOYMENT.md §5)
├── tasks.ps1                      # Windows helpers: lint, test, up, down, logs, migrate
│
├── docker/
│   ├── api/Dockerfile
│   ├── worker/Dockerfile          # + WeasyPrint system libs
│   ├── ui/Dockerfile
│   ├── serve/Dockerfile
│   ├── mlflow/Dockerfile
│   ├── postgres/init.sql          # databases automl/prefect/mlflow + least-privilege users
│   └── minio/{Dockerfile,minio-init.sh}        # buckets datasets/artifacts/exports/mlflow + app user policy
│
├── src/automl_forge/
│   ├── __init__.py                # __version__
│   ├── common/
│   │   ├── config.py              # Settings (pydantic-settings) + prod secret validator
│   │   ├── logging.py             # structlog setup + redaction
│   │   ├── errors.py              # domain exceptions
│   │   ├── enums.py               # TaskType, JobStatus, StageName (10), ModelRunStatus, DecidedBy
│   │   └── utils.py               # hashing, timing, seeding, csv escaping
│   │
│   ├── core/                      # pure ML engine – no web/DB imports
│   │   ├── context.py             # JobContext, AgentResult, AuditEntry, ArtifactRef
│   │   ├── schemas.py             # JobConfig + nested sections (MENU_CARD.md §14), ResolvedPlan, ProfileReport
│   │   ├── menu.py                # menu schema builder + presets (MENU_CARD.md §3, §15)
│   │   ├── planning.py            # resolve_plan(): precedence + validation V-01…V-15
│   │   ├── agents/
│   │   │   ├── ingestion.py       # stage load
│   │   │   ├── profiler.py        # stage profile (+ light profile at upload)
│   │   │   ├── cleaner.py         # stage clean
│   │   │   ├── splitter.py        # stage split
│   │   │   ├── preprocessor.py    # stage preprocess (pipeline factory)
│   │   │   ├── trainer.py         # stage train
│   │   │   ├── evaluator.py       # stage compare
│   │   │   ├── explainer.py       # stage explain
│   │   │   ├── reporter.py        # stage report
│   │   │   ├── packager.py        # stage package
│   │   │   └── insight.py         # optional LLM (bonus B1)
│   │   ├── eda/                   # EDA engine used by the Profiler (AGENTS.md §3)
│   │   │   ├── overview.py        # shape, dtypes, memory, duplicates, missing totals
│   │   │   ├── univariate.py      # histograms, box plots, top categories, skew/kurtosis
│   │   │   ├── missingness.py     # per-column bars, missingness matrix, co-missing correlation
│   │   │   ├── bivariate.py       # feature vs target plots + statistical tests
│   │   │   ├── correlations.py    # Pearson/Spearman, Cramér's V, high-correlation pairs
│   │   │   ├── association.py     # mutual-information ranking vs target
│   │   │   └── insights.py        # rule-based key findings
│   │   ├── processing/            # processing-option registry (Menu Card choices)
│   │   │   ├── registry.py        # ProcessingOption ABC, @register_option, lookup
│   │   │   └── steps/
│   │   │       ├── imputation.py        # mean, median, most_frequent, constant_zero, knn, constant_missing
│   │   │       ├── outliers.py          # iqr_cap, zscore_cap
│   │   │       ├── skew.py              # yeo_johnson
│   │   │       ├── scaling.py           # standard, minmax, robust
│   │   │       ├── encoding.py          # onehot, ordinal, target
│   │   │       ├── feature_selection.py # variance, mutual_info, model_based
│   │   │       ├── imbalance.py         # class_weight, smote, undersample
│   │   │       └── target_transform.py  # log1p, yeo_johnson
│   │   ├── transformers/          # custom sklearn transformers
│   │   │   ├── winsorizer.py      # IQR capping
│   │   │   ├── zscore_capper.py
│   │   │   └── datetime_features.py
│   │   ├── registry/              # algorithm plugin registry
│   │   │   ├── base.py            # AlgorithmPlugin ABC, @register, ExplainerKind
│   │   │   ├── registry.py        # discovery + lookup
│   │   │   └── plugins/           # 14 built-ins (MENU_CARD.md §8)
│   │   │       ├── logistic_regression.py
│   │   │       ├── linear_models.py      # ridge, elastic_net
│   │   │       ├── decision_tree.py
│   │   │       ├── random_forest.py
│   │   │       ├── extra_trees.py
│   │   │       ├── gradient_boosting.py  # gradient_boosting, hist_gradient_boosting
│   │   │       ├── xgboost_plugin.py
│   │   │       ├── lightgbm_plugin.py
│   │   │       ├── svm.py
│   │   │       ├── knn.py
│   │   │       ├── naive_bayes.py
│   │   │       └── mlp.py
│   │   ├── metrics.py             # metric registry
│   │   ├── tuning.py              # Optuna study factory + budget manager
│   │   ├── plots.py               # matplotlib PNG + Plotly JSON builders
│   │   └── templates/
│   │       ├── eda_report.html.j2
│   │       ├── report.html.j2
│   │       ├── model_card.md.j2
│   │       ├── zip_readme.txt.j2
│   │       └── inference/         # predict.py.j2, app.py.j2, Dockerfile.j2, requirements.txt.j2
│   │
│   ├── orchestration/
│   │   ├── flows.py               # automl_flow (+ --local mode)
│   │   ├── tasks.py               # Prefect tasks wrapping agents
│   │   ├── status.py              # stage() context manager → job_stages
│   │   ├── persist.py             # artifacts → MinIO, audit → cleaning_actions
│   │   ├── submit.py              # run_deployment() used by API
│   │   └── deploy.py              # registers deployment "automl-flow/default" on pool "automl-pool"
│   │
│   ├── db/
│   │   ├── base.py
│   │   ├── session.py
│   │   ├── models/                # one module per table in DATABASE.md §2
│   │   └── repositories/          # owner-scoped data access
│   │
│   ├── storage/s3.py              # upload/download/presign/delete/exists
│   ├── tracking/mlflow_client.py  # experiments, nested runs, registry alias
│   │
│   ├── services/
│   │   ├── auth_service.py
│   │   ├── dataset_service.py     # upload, light profile, preview
│   │   ├── menu_service.py        # menu schema, presets, plan preview
│   │   ├── job_service.py         # create, cancel, rerun, delete
│   │   ├── results_service.py
│   │   ├── export_service.py      # presigned download
│   │   └── deployment_service.py
│   │
│   ├── api/
│   │   ├── main.py                # app factory, middleware, routers under /api/v1
│   │   ├── deps.py                # current_user, admin_user, db session, pagination
│   │   ├── security.py            # JWT, hashing, API keys
│   │   ├── middleware.py          # request_id, logging, security headers
│   │   ├── ratelimit.py           # slowapi limits
│   │   ├── errors.py              # exception → problem+json
│   │   ├── schemas/
│   │   └── routers/
│   │       ├── health.py          # /health, /ready
│   │       ├── auth.py
│   │       ├── datasets.py
│   │       ├── options.py         # /algorithms, /metrics, /options/menu, /presets
│   │       ├── jobs.py            # /jobs, /jobs/plan, status, cancel, rerun
│   │       ├── results.py
│   │       ├── downloads.py
│   │       ├── deployments.py
│   │       └── admin.py
│   │
│   ├── serve/                     # Phase 23
│   │   ├── app.py                 # /v1/predict/{deployment_id}
│   │   ├── loader.py              # MLflow registry loader, LRU cache
│   │   └── drift.py               # Evidently reports
│   │
│   └── ui/                        # Streamlit
│       ├── Home.py                # sign in / create account, then the latest jobs
│       ├── style.css              # the whole look, in the landing page's language
│       ├── static/                # the two fonts, served by Streamlit
│       ├── api_client.py          # typed wrapper, token refresh
│       ├── session.py             # page setup, client in the browser session, errors, login guard, dialogs
│       ├── components/
│       │   ├── markup.py          # escaped HTML: status, tables, the plan and log sheets
│       │   ├── job_list.py        # job rows with their buttons (Home, Jobs)
│       │   ├── menu_card.py       # renders /options/menu schema dynamically
│       │   ├── column_overrides.py
│       │   ├── plan_view.py
│       │   ├── eda_view.py        # renders eda.json (Explore + Results → EDA)
│       │   ├── stage_tracker.py
│       │   ├── leaderboard.py
│       │   └── plots.py
│       └── pages/
│           ├── 1_Datasets.py      # upload, preview, Explore (light-profile EDA)
│           ├── 2_New_Job.py       # Menu Card wizard
│           ├── 3_Jobs.py          # history, rerun, delete
│           ├── 4_Job_Progress.py
│           ├── 5_Results.py
│           ├── 6_Deployments.py
│           └── 7_Admin.py         # visible to admins only
│
├── alembic/  (env.py, versions/)
├── alembic.ini
│
├── scripts/
│   ├── __init__.py
│   ├── run_local_pipeline.py      # chains agents without Prefect (Phases 7–17, debugging)
│   ├── seed_demo.py               # demo user + 3 demo datasets
│   ├── download_datasets.py       # 5 benchmark datasets → sample_data/
│   ├── benchmark.py               # writes docs/BENCHMARKS.md
│   └── cleanup_storage.py         # deleted datasets/jobs, prediction-log retention
│
├── sample_data/                   # titanic.csv, telco_churn.csv, house_prices.csv
├── site/                          # landing page: index.html + fonts/ (static, no build step)
│
├── tests/
│   ├── conftest.py
│   ├── unit/{core,api,services,ui}/
│   ├── property/                  # hypothesis: cleaner, plan resolver, menu combinations
│   ├── leakage/                   # blocking leakage suite
│   ├── integration/               # Postgres/MinIO/MLflow/Prefect
│   ├── e2e/                       # full compose stack
│   ├── golden/                    # benchmark score floors
│   └── fixtures/                  # tiny CSVs, malicious/ samples
│
├── docs/
│   ├── PROJECT_SPECS.md  ARCHITECTURE.md  MENU_CARD.md  AGENTS.md  WALKTHROUGH.md
│   ├── STRUCTURE.md  DATABASE.md  API.md  FEATURES.md  DEPLOYMENT.md
│   ├── SECURITYCHECK.md  TESTING.md  TODO.md  DECISIONS.md  CHANGELOG.md
│   └── BENCHMARKS.md              # generated in Phase 24
│
└── .github/
    ├── workflows/ci.yml  integration.yml  security.yml  release.yml  pages.yml
    ├── dependabot.yml
    ├── ISSUE_TEMPLATE/
    └── pull_request_template.md   # Definition of Done checklist (TESTING.md §7)
```

## Conventions
- **src layout:** tests import the installed package (`pip install -e .`).
- One module = one responsibility; agents stay under ~300 lines.
- Tests mirror source paths: `core/agents/cleaner.py` ↔ `tests/unit/core/test_cleaner.py`.
- Branch per phase: `phase/NN-short-name`. Squash-merge, then tag `phase-NN` (bonus: `phase-B1`).
- Conventional Commits: `feat(cleaner): …`, `fix(api): …`, `test(leakage): …`, `docs: …`.
- Stage names, statuses and enums are defined once in `common/enums.py` and match DATABASE.md §3.
