# AutoML Forge

> **Upload a dataset → choose from a Menu Card how to clean, process and model it (or leave everything on Auto) → get a cleaned dataset, compared models, explanations, a dashboard and a downloadable ZIP.**

**[Landing page](https://pratikpatel18.github.io/automlf/)** · [Screenshots](#screenshots) · [Quick start](#5-quick-start-windows-11-powershell) · [What's new](#whats-new-december-2026)

AutoML Forge is a production-grade, no-code AutoML platform for **tabular data** (binary classification, multiclass classification, regression). Every stage runs as an orchestrated, observable, reproducible pipeline:
- profiling & EDA (exploratory data analysis)
- cleaning
- preprocessing
- training & tuning
- comparison
- explainability
- reporting
- packaging

Final Year B.Tech Project, Computer Science (AI/ML)
Author: Pratik Patel · GitHub: [`pratikpatel18`](https://github.com/pratikpatel18) · Repo: `automlf`

---

## 1. The problem

A new tabular dataset needs the same repetitive steps every time:
- inspect it, fix missing values and types
- encode, scale
- try several algorithms, tune them, compare them fairly
- explain the winner and hand over something reusable

Done by hand, this is slow, error-prone (especially **data leakage**) and rarely documented. Existing AutoML libraries are for programmers, and they **hide the decisions** they make about your data.

## 2. The solution

1. **Upload** a CSV / Excel / Parquet file and **explore** it right away (quick EDA).
2. **Fill in the Menu Card**:
   - target
   - preset (Quick / Balanced / Thorough)
   - cleaning steps; imputation, outlier, scaling, encoding, feature-selection, imbalance and target-transform options
   - per-column overrides
   - algorithms, tuning budget, metric
   - explainability and output options

   Everything defaults to **Auto**.
3. **Review the plan**: see in plain words what will happen to each column, and why, before any compute is spent.
4. **Run** and watch every stage live. You can cancel at any time.
5. **Explore** the results: full EDA (feature-vs-target analysis, statistical tests, correlations, key insights), audit log (who decided what: you, auto rules or the system), leaderboard, evaluation plots, SHAP explanations.
6. **Download** one ZIP: cleaned data, reports, the best model pipeline, a Jupyter notebook that walks through the run, a ready-to-run inference kit, and the exact config to run it again.
7. *(Optional)* **Deploy** the best model as a REST endpoint with an API key, and check later whether the incoming data has drifted.

## 3. What makes it different

| Feature | Why it matters |
|---|---|
| **Built-in EDA** | Feature-vs-target plots, statistical tests and key insights before and after modelling |
| **Menu Card with Auto defaults** | Beginners click Run; experts control every step and column |
| **Plan preview** | Decisions are visible before compute is spent |
| **Audit log with `decided_by`** | Every data change has an owner (user / auto / system) and a reason |
| **Leakage-safe by design** | All stateful steps are fitted inside a scikit-learn pipeline, on training folds only |
| **Plugin registries** | A new algorithm or processing option is one file, and it appears in the menu automatically |
| **Real orchestration** | Prefect flow with retries, timeouts, cancellation, live per-stage status; a job whose worker dies is marked failed, not left running |
| **Reproducible, portable output** | Seeds + config + versions + MLflow runs; the ZIP's `config.yaml` runs the same job again, and its inference kit works without AutoML Forge (Python or Docker) |
| **Plain-language dashboard** | The plan and the decision log need no code to read; works on phones and by keyboard |
| **Safe defaults** | Uploads are checked first, only the dashboard and the model server are open to the network, and a daily cleanup really removes what users deleted |

### Architecture

```mermaid
flowchart LR
    B([Browser]) --> UI[Streamlit dashboard<br/>:8501]
    UI -- "HTTP + JWT" --> API[FastAPI API<br/>:8000]
    C([API client]) -- "X-API-Key" --> SV[Model server<br/>:8100]
    API --> PG[(PostgreSQL<br/>app · prefect · mlflow)]
    API --> S3[(MinIO<br/>datasets · artifacts · exports)]
    API -- "submit job" --> PF[Prefect server<br/>:4200]
    PF --> W[Prefect worker<br/>10-stage ML flow]
    W --> PG
    W --> S3
    W --> ML[MLflow<br/>tracking + registry]
    SV -- "champion model" --> ML
    SV -- "prediction logs" --> PG
    API -- "drift report" --> SV
```

The API never trains anything: it validates, stores and submits. The worker runs the pipeline; the
model server loads the registered champion. A small `cleanup` service removes deleted data once a day. More detail: [ARCHITECTURE.md](docs/ARCHITECTURE.md).

### Screenshots

Taken on 30 December 2026 with the Telco Churn demo table. The results come from a `quick` job. For the drift check, the model was sent 200 customers in their first year, so drift is expected.

| New Job: the plan, before anything runs | Results: the models compared |
|---|---|
| ![The plan for every column, with who decided it and why](docs/screenshots/new_job.png) | ![Leaderboard with cross-validation and test scores](docs/screenshots/results.png) |
| **Datasets: explore a table** | **Deployments: call the model, check for drift** |
| ![Column list and a chart of monthly charges](docs/screenshots/datasets.png) | ![A live model with its API call and a drift report](docs/screenshots/deployments.png) |

## 4. Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| API | FastAPI, Pydantic v2, Uvicorn |
| Orchestration | Prefect 3 |
| ML | scikit-learn, XGBoost, LightGBM, imbalanced-learn |
| Tuning | Optuna |
| Explainability | SHAP |
| Tracking / registry | MLflow |
| Database | PostgreSQL 16, SQLAlchemy 2, Alembic |
| Object storage | MinIO (S3 API) |
| Dashboard | Streamlit, Plotly |
| Reports | Jinja2 (HTML), WeasyPrint (PDF) |
| Drift | Evidently AI |
| Infra | Docker, Docker Compose, Caddy (prod) |
| Quality | pytest, hypothesis, ruff, mypy, bandit, pip-audit, gitleaks, trivy |
| CI/CD | GitHub Actions |
| Landing page | Static HTML on GitHub Pages |

Versions and the phase each one arrives in: [ARCHITECTURE.md §13](docs/ARCHITECTURE.md).

## 5. Quick start (Windows 11, PowerShell)

You need [Git](https://git-scm.com/downloads) and [Docker Desktop](https://www.docker.com/products/docker-desktop/), and Docker must be running. Give it 8 GB of memory if you can. With 4 GB, use small tables and the `quick` preset.

### First start
The first build downloads several GB and can take 20 minutes.

```powershell
git clone https://github.com/pratikpatel18/automlf.git
cd automlf
Copy-Item .env.example .env                      # these settings are fine on your own computer
docker compose up -d --build                     # build and start everything
docker compose exec api alembic upgrade head     # create the database tables
docker compose exec worker python -m automl_forge.orchestration.deploy   # register the pipeline
docker compose exec api python -m scripts.seed_demo                      # optional: demo user + 3 datasets
```

### First job
1. Open http://localhost:8501. Create an account, or sign in as `demo@automlforge.local` with the `DEMO_PASSWORD` from `.env`.
2. **Datasets:** upload a CSV, Excel or Parquet file. The demo user already has three tables.
3. **New Job:** choose the table, the column to predict and the `quick` preset. Click **Check the plan**, then **Run**. Telco Churn takes about 3 minutes on a laptop.
4. **Results:** see the leaderboard and the explanations. The ZIP is under **Downloads**.

### Stop, start and update

| To do this | Run |
|---|---|
| Stop and keep your data | `docker compose --profile serving stop` |
| Start again, with the model server (needed for **Deploy** and drift reports) | `docker compose --profile serving up -d` |
| Update after `git pull` | `docker compose --profile serving up -d --build`, then `docker compose exec api alembic upgrade head` |
| See what is running | `docker compose --profile serving ps` |
| Watch a job | `docker compose logs -f worker` |

### Addresses

| Service | URL |
|---|---|
| Dashboard | http://localhost:8501 |
| API docs | http://localhost:8000/docs |
| Prefect UI | http://localhost:4200 |
| MLflow UI | http://localhost:5000 |
| MinIO console | http://localhost:9001 |
| Model server (optional) | http://localhost:8100 |

Other computers on your network can open only the dashboard and the model server. MLflow and Prefect have no login, so never make their ports public.

If something does not start: [DEPLOYMENT.md §9](docs/DEPLOYMENT.md). Updating in detail: [DEPLOYMENT.md §8](docs/DEPLOYMENT.md). For a server with HTTPS: [DEPLOYMENT.md §5](docs/DEPLOYMENT.md).

## 6. Documentation map

| File | Contents |
|---|---|
| [PROJECT_SPECS.md](docs/PROJECT_SPECS.md) | Goals, scope, functional & non-functional requirements |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | System design, containers, flow, storage, registries, tech inventory |
| [MENU_CARD.md](docs/MENU_CARD.md) | **Every user option**: presets, choices, defaults, auto rules, validation |
| [AGENTS.md](docs/AGENTS.md) | The 10 pipeline stages' agents: rules, contracts, outputs |
| [WALKTHROUGH.md](docs/WALKTHROUGH.md) | User demo script, developer flow, extending & debugging |
| [STRUCTURE.md](docs/STRUCTURE.md) | Repository layout |
| [DATABASE.md](docs/DATABASE.md) | Schema, state machines, migrations, retention |
| [API.md](docs/API.md) | REST endpoints with examples |
| [FEATURES.md](docs/FEATURES.md) | Features, priorities, acceptance criteria, phases |
| [DEPLOYMENT.md](docs/DEPLOYMENT.md) | Local, CI and cloud deployment, backups, troubleshooting |
| [SECURITYCHECK.md](docs/SECURITYCHECK.md) | Threat model, checklist and accepted risks |
| [TESTING.md](docs/TESTING.md) | Test strategy, catalogue, CI gates, Definition of Done |
| [BENCHMARKS.md](docs/BENCHMARKS.md) | Scores on five public datasets and how they were measured |
| [TODO.md](docs/TODO.md) | **25-phase build plan** (+ 1 bonus) and the brief → phase map |
| [DECISIONS.md](docs/DECISIONS.md) | 21 Architecture Decision Records |
| [CHANGELOG.md](docs/CHANGELOG.md) | Version history and planned versions |
| [viva/slides.md](docs/viva/slides.md) | Slides for the viva (Marp) |

### Single source of truth
To keep the docs consistent, each fact is defined in exactly **one** file. The others link to it.

| Fact | Owner file |
|---|---|
| User options, defaults, auto rules, validation V-xx / W-xx, presets, algorithm list, metric list | MENU_CARD.md |
| Stage names (10) and order, ZIP layout, storage layout, ports, budget formula, tech versions | ARCHITECTURE.md |
| Agent decision rules (type inference, cleaning order, leakage detection, explainers) | AGENTS.md |
| Tables, columns, statuses and state machines | DATABASE.md |
| Endpoints, payloads, error format, rate limits | API.md |
| Phases and their order | TODO.md |
| Environment variables | DEPLOYMENT.md |
| Test catalogue and coverage targets | TESTING.md |

## 7. Project brief coverage

| # | Brief item | Where |
|---|---|---|
| 1 | Repo setup, Docker Compose, FastAPI skeleton, PostgreSQL + MinIO | Phases 0–2 |
| 2 | Dataset upload + options menu | Phases 4, 10, 20 · MENU_CARD.md |
| 3 | Profiling engine + EDA | Phases 5–6 (Explore view: 20) |
| 4 | Cleaning engine + audit log | Phase 7 |
| 5 | Leakage-safe preprocessing | Phase 8 |
| 6 | Algorithm plugin registry | Phase 9 |
| 7 | Parallel training + Optuna + MLflow | Phases 11–13, 18 |
| 8 | Comparison & leaderboard | Phase 14 |
| 9 | SHAP explainability | Phase 15 |
| 10 | Prefect DAG with retries & live status | Phase 18 |
| 11 | Streamlit dashboard | Phases 20–21 |
| 12 | PDF report + ZIP export | Phases 16–17 |
| 13 | Tests, CI, demo datasets | Every phase · 0, 4, 24 |
| 14 | One-click deployment + drift (optional) | Phase 23 |

## 8. Status
Phases 0–23 are built and tested; Phase 24 (release) is in progress ([TODO.md](docs/TODO.md)).
GitHub runs over 700 unit tests, over 130 integration tests on the real stack, and security scans for every pull request.

### What's new (December 2026)
- **New dashboard**, laid out like the [landing page](https://pratikpatel18.github.io/automlf/): the menu along the top, the plan and the decision log in plain words.
- **Notebook in the ZIP**: `notebook.ipynb` shows the data, the scores and the plots, retrains the model and predicts new rows.
- **Exported and deployed models read new rows exactly like training did.** Before, some columns gave wrong predictions without an error. Run jobs from before 30 December 2026 again.
- **Adding an option or an algorithm** really takes one file now, and the ZIP names the libraries it needs.
- **Jobs**: a dead worker no longer leaves a job running, a queued job is cancelled at once, and a ZIP's `config.yaml` can be run again.
- **Security**: MLflow, Prefect, MinIO and the API answer on this computer only, containers have fewer rights, and Brotli-compressed Parquet files are refused (CVE-2026-111497).

The full list: [CHANGELOG.md](docs/CHANGELOG.md).

### Benchmarks
`balanced` preset, 5-minute tuning budget, held-out test split, measured on 20 December 2026 ([BENCHMARKS.md](docs/BENCHMARKS.md)):

| Dataset | Metric | Score | Best model |
|---|---|---|---|
| Titanic | ROC AUC | 0.857 | XGBoost |
| Telco Churn | ROC AUC | 0.844 | LightGBM |
| Adult Income | ROC AUC | 0.933 | LightGBM |
| House Prices | RMSE | 28,999 | LightGBM |
| Wine Quality (7 classes) | F1 macro | 0.286 | Random forest |

Light load test: 20 concurrent users for 90 s, 3 parallel jobs, 0 failures in 1,657 requests.

## 9. License
[MIT](LICENSE)
