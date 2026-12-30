# Deployment — AutoML Forge

| Environment | Where | Purpose |
|---|---|---|
| **local-dev** | Windows 11 + Docker Desktop (WSL2) | Daily development, hot reload |
| **ci** | GitHub Actions (ubuntu-latest) | Automated tests on each PR |
| **demo / prod** | One cloud VM + Docker Compose + Caddy (HTTPS) | Viva demo, portfolio link (Phase 24) |

Kubernetes is deliberately not used (ADR-012). api, ui and worker are stateless, so a later move to K8s is possible.

Related: [ARCHITECTURE.md](ARCHITECTURE.md) §2 · [SECURITYCHECK.md](SECURITYCHECK.md) §2.9

---

## 1. Prerequisites (Windows)

| Tool | Version | Check |
|---|---|---|
| Docker Desktop (WSL2 backend) | ≥ 4.30 | `docker version` |
| Git | ≥ 2.40 | `git --version` |
| Python | 3.11.x (for tests outside Docker) | `py -3.11 --version` |
| VS Code | Python, Ruff, Docker extensions | |

Docker Desktop → Settings → Resources: **≥ 8 GB RAM and 4 CPUs**. The worker alone is limited to 6 GB; the other services need about 2 GB.

## 2. Environment variables (`.env`, template `.env.example`)

```dotenv
# ---------- app ----------
APP_ENV=local                         # local | ci | prod
APP_VERSION=0.1.0
SECRET_KEY=change-me                  # python -c "import secrets;print(secrets.token_urlsafe(48))"
ACCESS_TOKEN_MINUTES=15
REFRESH_TOKEN_DAYS=7
CORS_ORIGINS=http://localhost:8501
MAX_UPLOAD_MB=200
MAX_ROWS=1000000
MAX_COLS=500
LIGHT_PROFILE_SAMPLE_ROWS=100000      # light profile at upload (Menu Card)
MAX_ACTIVE_JOBS_PER_USER=2            # validation rule V-16
MAX_PARALLEL_TRAINERS=2               # concurrent trainers per job
DEMO_PASSWORD=change-me-demo          # used by scripts/seed_demo.py; at least 10 characters

# ---------- postgres ----------
POSTGRES_HOST=postgres
POSTGRES_PORT=5432
POSTGRES_SUPERUSER_PASSWORD=change-me
AUTOML_DB=automl
AUTOML_DB_USER=automl_app
AUTOML_DB_PASSWORD=change-me
PREFECT_DB_PASSWORD=change-me
MLFLOW_DB_PASSWORD=change-me

# ---------- minio / s3 ----------
S3_ENDPOINT_URL=http://minio:9000
S3_PUBLIC_ENDPOINT_URL=http://localhost:9000   # host used in presigned URLs (must be reachable by the browser)
MINIO_ROOT_USER=change-me-admin
MINIO_ROOT_PASSWORD=change-me-long
S3_ACCESS_KEY=automl-app
S3_SECRET_KEY=change-me-long
S3_BUCKET_DATASETS=datasets
S3_BUCKET_ARTIFACTS=artifacts
S3_BUCKET_EXPORTS=exports
S3_BUCKET_MLFLOW=mlflow
PRESIGNED_URL_SECONDS=600

# ---------- mlflow ----------
MLFLOW_TRACKING_URI=http://mlflow:5000
MLFLOW_S3_ENDPOINT_URL=http://minio:9000
AWS_ACCESS_KEY_ID=${S3_ACCESS_KEY}             # read by MLflow's boto3
AWS_SECRET_ACCESS_KEY=${S3_SECRET_KEY}

# ---------- prefect ----------
PREFECT_API_URL=http://prefect-server:4200/api
PREFECT_WORK_POOL=automl-pool
PREFECT_DEPLOYMENT_NAME=automl-flow/default

# ---------- ui / serve ----------
API_BASE_URL=http://api:8000/api/v1
SERVE_PUBLIC_URL=http://localhost:8100

# ---------- optional: Insight Agent (bonus B1) ----------
INSIGHT_AGENT_ENABLED=false
INSIGHT_PROVIDER=anthropic            # anthropic | ollama
ANTHROPIC_API_KEY=
OLLAMA_URL=http://host.docker.internal:11434
```

- `.env` is git-ignored.
- With `APP_ENV=prod`, the app refuses to start while any value still starts with `change-me` (S-SEC-2).

## 3. `docker-compose.yml` (outline)

```yaml
name: automl-forge
x-app: &app
  env_file: .env
  restart: unless-stopped
  security_opt: ["no-new-privileges:true"]

services:
  postgres:
    image: postgres:16-alpine
    environment: { POSTGRES_PASSWORD: "${POSTGRES_SUPERUSER_PASSWORD}" }
    volumes:
      - pgdata:/var/lib/postgresql/data
      - ./docker/postgres/init.sh:/docker-entrypoint-initdb.d/init.sh:ro
    healthcheck: { test: ["CMD-SHELL", "pg_isready -U postgres"], interval: 5s, retries: 10 }

  minio:
    image: chainguard/minio:latest
    command: server /data --console-address ":9001"
    environment: { MINIO_ROOT_USER: "${MINIO_ROOT_USER}", MINIO_ROOT_PASSWORD: "${MINIO_ROOT_PASSWORD}" }
    ports: ["127.0.0.1:9000:9000", "127.0.0.1:9001:9001"]
    volumes: [miniodata:/data]
    healthcheck: { test: ["CMD", "mc", "ready", "local"], interval: 5s, retries: 10 }

  minio-init:
    build: ./docker/minio                 # Alpine + mc (official minio/mc no longer on Docker Hub)
    depends_on: { minio: { condition: service_healthy } }
    entrypoint: ["/bin/sh", "/init/minio-init.sh"]   # buckets + app user + policy
    volumes: [./docker/minio:/init:ro]
    env_file: .env

  mlflow:
    build: ./docker/mlflow
    command: >
      mlflow server --host 0.0.0.0 --port 5000
      --backend-store-uri postgresql://mlflow:${MLFLOW_DB_PASSWORD}@postgres:5432/mlflow
      --artifacts-destination s3://mlflow --serve-artifacts
    ports: ["127.0.0.1:5000:5000"]    # no login: never open this to the network
    depends_on:
      postgres: { condition: service_healthy }
      minio-init: { condition: service_completed_successfully }
    <<: *app

  prefect-server:
    image: prefecthq/prefect:3-python3.11
    command: prefect server start --host 0.0.0.0
    environment:
      PREFECT_API_DATABASE_CONNECTION_URL: postgresql+asyncpg://prefect:${PREFECT_DB_PASSWORD}@postgres:5432/prefect
    ports: ["127.0.0.1:4200:4200"]    # no login either
    depends_on: { postgres: { condition: service_healthy } }
    restart: unless-stopped

  api:
    build: { context: ., dockerfile: docker/api/Dockerfile }
    ports: ["127.0.0.1:8000:8000"]
    command: [uvicorn, ..., --proxy-headers, --forwarded-allow-ips, "*"]   # the visitor's address, for the sign-in limit
    depends_on: [postgres, minio-init, prefect-server, mlflow]
    healthcheck: { test: ["CMD", "curl", "-f", "http://localhost:8000/api/v1/health"], interval: 10s }
    <<: *app

  cleanup:                                 # removes what users deleted (DATABASE.md §6)
    build: { context: ., dockerfile: docker/api/Dockerfile }
    command: ["sh", "-c", "while true; do python -m scripts.cleanup_storage; sleep 86400; done"]
    depends_on: [api, mlflow]
    <<: *app

  worker:
    build: { context: ., dockerfile: docker/worker/Dockerfile }
    command: prefect worker start --pool automl-pool --type process
    depends_on: [api]
    deploy: { resources: { limits: { cpus: "3", memory: 6g } } }
    <<: *app

  ui:
    build: { context: ., dockerfile: docker/ui/Dockerfile }
    ports: ["8501:8501"]
    depends_on: [api]
    <<: *app

  serve:                                   # Phase 23
    build: { context: ., dockerfile: docker/serve/Dockerfile }
    ports: ["8100:8100"]
    profiles: ["serving"]
    depends_on: [mlflow, postgres]
    <<: *app

volumes: { pgdata: {}, miniodata: {} }
```

### Dockerfile pattern (api / worker / ui / serve)
```dockerfile
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 \
    # worker only (WeasyPrint): libpango-1.0-0 libpangoft2-1.0-0 libharfbuzz0b fonts-dejavu-core
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY requirements/base.txt requirements/base.txt
RUN pip install -r requirements/base.txt
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-deps .
USER app
CMD ["uvicorn", "automl_forge.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
```
- `libgomp1` is needed by LightGBM/XGBoost.
- The UI image installs `requirements/ui.txt`; the serve image installs `requirements/serve.txt`.

## 4. Local deployment (PowerShell)

```powershell
# 1. clone + configure
git clone https://github.com/pratikpatel18/automlf.git
cd automlf
Copy-Item .env.example .env
notepad .env

# 2. build and start
docker compose up -d --build
docker compose ps                                  # wait until all are healthy

# 3. database schema
docker compose exec api alembic upgrade head

# 4. register the Prefect deployment (once, and after flow code changes) — from Phase 18
docker compose exec worker python -m automl_forge.orchestration.deploy

# 5. demo user + 3 demo datasets (optional)
docker compose exec api python -m scripts.seed_demo

# 6. open the dashboard
Start-Process http://localhost:8501
```

| URL | Service |
|---|---|
| http://localhost:8501 | Dashboard |
| http://localhost:8000/docs | API docs |
| http://localhost:4200 | Prefect UI |
| http://localhost:5000 | MLflow UI |
| http://localhost:9001 | MinIO console |
| http://localhost:8100 | Model server (`--profile serving`) |

Other computers on your network can open only the dashboard and the model server. The rest answers on this computer alone.

```powershell
docker compose logs -f worker                      # watch pipeline runs
docker compose up -d --scale worker=2              # more parallel jobs
docker compose --profile serving up -d serve       # model server (Phase 23)
docker compose --profile serving down              # stop, keep data
docker compose --profile serving down -v           # stop and DELETE all data
```

`docker-compose.override.yml` (dev, auto-loaded) publishes Postgres on `127.0.0.1:5432` for host-side tests and migrations; hot-reload mounts come later. For fast bind mounts, keep the repo in the WSL2 filesystem.

## 5. Cloud demo deployment (single VM, Phase 24)

**Size:** 4 vCPU / 16 GB / 60 GB SSD, Ubuntu 24.04. Any of: AWS `t3.xlarge`, GCP `e2-standard-4`, Azure `B4ms`.

```bash
sudo apt update && sudo apt install -y docker.io docker-compose-v2 git ufw
sudo usermod -aG docker $USER && newgrp docker
git clone https://github.com/pratikpatel18/automlf.git && cd automlf
cp .env.example .env && nano .env     # APP_ENV=prod, fresh secrets, real domains in CORS_ORIGINS / S3_PUBLIC_ENDPOINT_URL / SERVE_PUBLIC_URL,
                                      # and UI_DOMAIN, API_DOMAIN, FILES_DOMAIN, MODEL_DOMAIN (four DNS A records to the VM)
docker compose -f docker-compose.yml -f docker-compose.prod.yml --profile serving up -d --build
docker compose exec api alembic upgrade head
docker compose exec worker python -m automl_forge.orchestration.deploy
sudo ufw allow 22,80,443/tcp && sudo ufw enable
```

`docker-compose.prod.yml`:
- Removes host port mappings from all services except `caddy`. Prefect (4200) and MLflow (5000) stay on `127.0.0.1` for SSH tunnels only. (`docker compose ... config` shows the result; checked in Phase 24.)
- The API and the model server run with `--proxy-headers`, so per-IP rate limits see the real client address from Caddy's `X-Forwarded-For` and not Caddy's own. This is safe only because no port of those services is published.
- `WEB_CONCURRENCY=2`: two API processes. Locally there is one: uvicorn kills one of several that does not answer for 5 seconds, as happens on a small laptop when a job starts.
- `BEHIND_PROXY=1` on the dashboard makes it pass that address on to the API. Set it only with a proxy in front: otherwise a visitor could write any address and dodge the sign-in limit.
- Adds `caddy` with the repo's `Caddyfile` (the four names come from `.env`):
`{$UI_DOMAIN}` → `ui:8501`, `{$API_DOMAIN}` → `api:8000`, `{$FILES_DOMAIN}` → `minio:9000` (presigned downloads), `{$MODEL_DOMAIN}` → `serve:8100`. Caddy needs each block over several lines: a one-line `name { reverse_proxy … }` is a syntax error.
- Admin UIs: `ssh -L 4200:127.0.0.1:4200 -L 5000:127.0.0.1:5000 ubuntu@<vm-ip>`.
- To use real S3/GCS instead of MinIO, change only `S3_*` variables (ADR-007).

## 6. Backups & restore

`scripts/backup.sh` does all of the following (on Windows Git Bash run it with `MSYS_NO_PATHCONV=1`) and prunes to 7 daily + 4 weekly (`0 3 * * * /home/ubuntu/automlf/scripts/backup.sh`). By hand:

```bash
# nightly cron
docker compose exec -T postgres pg_dump -U postgres -Fc automl > backups/automl_$(date +%F).dump
docker compose exec -T postgres pg_dump -U postgres -Fc mlflow > backups/mlflow_$(date +%F).dump
docker run --rm --network automl-forge_default -v "$PWD/backups/minio:/backup" --env-file .env automl-forge-minio-init \
  sh -c 'mc alias set src http://minio:9000 "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD" && mc mirror --overwrite src /backup'
# restore
docker compose exec -T postgres pg_restore -U postgres -d automl --clean < backups/automl_2026-12-16.dump
```
Keep 7 daily and 4 weekly backups. Copy them off the VM, encrypted (S-INF-5).

## 7. CI/CD

| Workflow | Trigger | Steps | Introduced |
|---|---|---|---|
| `ci.yml` | each push / PR | ruff, format check, mypy, unit + property + leakage, coverage floor (TESTING.md §2) | Phase 0 (grows every phase) |
| `integration.yml` | PRs to `main` | the compose stack, then `pytest -m integration`: migrations up/down/up, API, whole jobs end to end | Phase 2 (whole jobs from 21) |
| `security.yml` | PRs + weekly | bandit, pip-audit, gitleaks, trivy | Phase 22 |
| `release.yml` | tag `v*` | build/push images to `ghcr.io/pratikpatel18/automlf-<service>:<tag>`, GitHub release from CHANGELOG | Phase 24 |
| `pages.yml` | changes to `site/` on `main`, or by hand | publish the landing page to https://pratikpatel18.github.io/automlf/ (needs Settings → Pages → Source: GitHub Actions) | Phase 24 |

Deploy on release: SSH action → `git pull && docker compose pull && docker compose up -d && docker compose exec api alembic upgrade head`.

## 8. Upgrade procedure
1. Read the CHANGELOG for migrations and breaking changes.
2. Back up (§6).
3. `git pull` → `docker compose --profile serving up -d --build`. Without the profile the model server keeps its old code.
4. `alembic upgrade head`. Re-run `orchestration.deploy` if flow code changed.
5. Smoke test: `/api/v1/ready` → upload Titanic → `quick` preset job → download ZIP.

## 9. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Job stays `queued` | Worker down or deployment not registered → `docker compose logs worker`; run `orchestration.deploy` |
| Worker exit code 137 | Out of memory → more Docker RAM, lower `MAX_PARALLEL_TRAINERS`, use `data.sample_rows` |
| Job `failed`: "The worker stopped in the middle of this run" | The worker was restarted or ran out of memory (see above), or Postgres was restarted. Run the job again |
| Download link fails in browser | `S3_PUBLIC_ENDPOINT_URL` not reachable from the browser |
| `libgomp.so.1` missing | Add `libgomp1` to the image |
| PDF generation fails | Pango/HarfBuzz libraries missing in the worker image |
| Port already in use | `netstat -ano \| findstr :8000`, stop the other process or change the host port |
| Menu Card shows no algorithms | Plugin import error at startup → `docker compose logs api` (registry discovery logs every plugin) |
