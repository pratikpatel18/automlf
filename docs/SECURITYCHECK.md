# Security Check — AutoML Forge

The full review happens in **Phase 22**. Some items are built earlier: auth in Phase 3, upload checks in Phase 4, Menu Card validation in Phase 10. Everything is re-checked before each release. Tick an item only after its **Verify** step has been done.

Related: [API.md](API.md) · [MENU_CARD.md](MENU_CARD.md) §13 · [TESTING.md](TESTING.md) §5.12 · [DEPLOYMENT.md](DEPLOYMENT.md)

---

## 1. Assets & threat model

| Asset | Why it matters |
|---|---|
| Uploaded datasets | May contain personal or business data |
| Models & exports | Leak properties of training data; joblib files can execute code when loaded |
| Credentials (passwords, JWT secret, S3 keys, deployment API keys) | Full account / storage compromise |
| Compute | Abuse through huge uploads, expensive menu options, endless jobs |

| Threat actor | Example attack |
|---|---|
| Anonymous user | Brute-force login, scan for open MinIO/Prefect/MLflow consoles |
| Authenticated malicious user | IDOR on jobs/presets/exports, malicious files, crafted Menu Card values, resource exhaustion |
| Supply chain | Vulnerable or typosquatted dependency, compromised GitHub Action |
| Misconfiguration | Secrets committed, debug docs exposed in prod, default passwords |

Trust boundaries:
- Browser ↔ UI/API: untrusted
- API ↔ internal services: trusted network
- Worker ↔ dataset contents: untrusted data

## 2. Checklist

### 2.1 Authentication & sessions (Phase 3)
- [x] **S-AUTH-1** bcrypt (cost 12) via the `bcrypt` package. *Verify:* DB hash starts with `$2b$12$`.
- [x] **S-AUTH-2** Password ≥ 10 chars + common-password blocklist. *Verify:* unit test.
- [x] **S-AUTH-3** Lockout after 5 failures for 15 min + 10/min/IP rate limit. *Verify:* integration test.
- [x] **S-AUTH-4** JWT HS256, 15-min access, `SECRET_KEY` ≥ 48 random bytes; `exp`, `iat`, `sub`, `jti` validated. *Verify:* expired/forged/`alg=none` tokens → 401.
- [x] **S-AUTH-5** Refresh tokens stored as SHA-256, rotated on use, revoked on logout. *Verify:* reuse → 401.
- [x] **S-AUTH-6** Same message for unknown email and wrong password. *Verify:* test.

### 2.2 Authorization
- [x] **S-AZ-1** Every repository query is scoped by `owner_id` (datasets, jobs, presets, exports, deployments). *Verify:* IDOR suite → 404 everywhere.
- [x] **S-AZ-2** Admin routes require `role=admin`. *Verify:* 403 test.
- [x] **S-AZ-3** Presigned URLs are generated only after the ownership check, expire after 600 s, and cover one object. *Verify:* expired URL → 403 from MinIO.
- [x] **S-AZ-4** Deployment API keys: 32 random bytes, prefix `amf_`, stored as SHA-256, shown once, rotatable. *Verify:* DB inspection. (`test_deployments.py`: the row holds only the hash and the 12-character prefix; a rotated key kills the old one.)

### 2.3 File upload (Phase 4)
- [x] **S-UP-1** Extension allowlist (`.csv`, `.xlsx`, `.parquet`) **and** magic bytes (ZIP header for xlsx, `PAR1` for parquet, text sniffing for csv). *Verify:* renamed `.exe` → 415.
- [x] **S-UP-2** Size limit enforced while streaming. *Verify:* 201 MB → 413.
- [x] **S-UP-3** Storage keys are UUIDs; original filenames are sanitized for display only. *Verify:* `../../etc/passwd.csv` stored safely.
- [x] **S-UP-4** XLSX via openpyxl read-only (no macros, no external links); `defusedxml` installed. *Verify:* zip-bomb and billion-laughs fixtures rejected.
- [x] **S-UP-5** Pickle/joblib/`.pkl` uploads are never accepted; only server-produced models are loaded. *Verify:* `.pkl` → 415.
- [x] **S-UP-6** Row/column limits checked before a full parse (Parquet metadata, chunked CSV count). *Verify:* 600-column fixture → 422.
- [ ] **S-UP-7** Parsing has a timeout and memory guard. *Status:* memory is bounded by the row/column limits; there is no wall-clock timeout yet (shortcut in `core/loaders.py`). *Verify:* pathological CSV fixture. *Open:* see §5.
- [x] **S-UP-8** Brotli-compressed Parquet is refused from the file's footer, before anything is unpacked (CVE-2026-111497). *Verify:* one Brotli column → 422.

### 2.4 Menu Card input (Phase 10)
- [x] **S-MENU-1** Every option is a closed enum (`Literal`) or a bounded number in Pydantic; unknown keys are rejected (`extra="forbid"`). *Verify:* unknown field → 422.
- [x] **S-MENU-2** Free-text inputs are limited: `missing_tokens` ≤ 20 × 20 chars; preset/job names ≤ 100/200 chars; column names must exist in the dataset (V-11, V-12). *Verify:* tests.
- [x] **S-MENU-3** No option is ever evaluated as code. Options map to registry entries only. Raw hyperparameters are not accepted in v1 (ADR-009). *Verify:* bandit, grep for `eval`/`exec` in CI.
- [x] **S-MENU-4** Expensive options are bounded: `knn` imputation ≤ 100k rows (V-08), one-hot ≤ 100 levels (V-09), budget ≤ 60 min, trials ≤ 500, `MAX_ACTIVE_JOBS_PER_USER` (V-16), rate limits on `/jobs/plan` and `/jobs`. *Verify:* tests.
- [x] **S-MENU-5** Saved presets are owner-scoped and validated on save and on use. *Verify:* IDOR + invalid-preset tests.

### 2.5 Output safety (Phases 16–17)
- [x] **S-OUT-1** CSV formula injection: cells starting with `=`, `+`, `-`, `@`, tab or CR get a `'` prefix in exported CSVs. *Verify:* `=HYPERLINK(...)` fixture.
- [x] **S-OUT-2** Jinja2 autoescape on for the final report and the EDA report; no user-supplied HTML. *Verify:* `<script>` column name renders as text.
- [x] **S-OUT-3** ZIP built from server-generated files with fixed internal paths (no zip-slip). *Verify:* entry-list test.
- [x] **S-OUT-4** ZIP `README.txt` and the model card warn that joblib files execute code and must only be loaded from trusted sources.
- [x] **S-OUT-5** ZIP SHA-256 stored and shown.
- [x] **S-OUT-6** `output.include_cleaned_data=false` produces a ZIP without the data, the notebook and the EDA report. What a model keeps by itself (svm, knn, KNN imputation) is warned about before the run (W-07) and in the ZIP's README. *Verify:* test.

### 2.6 Execution safety
- [x] **S-EX-1** No `eval`, `exec`, `pickle.loads` or `yaml.load` (unsafe) on user input. *Verify:* bandit + ruff `S` rules.
- [x] **S-EX-2** Worker runs as non-root (uid 10001) with CPU/memory limits; job timeout = budget × 1.5 + 10 min.

### 2.7 Web & API
- [x] **S-WEB-1** SQL only through the SQLAlchemy ORM / bound parameters.
- [x] **S-WEB-2** Pydantic validation on every body and query (strict types, max lengths, `extra="forbid"`).
- [x] **S-WEB-3** CORS limited to `CORS_ORIGINS`; never `*` with credentials.
- [x] **S-WEB-4** Security headers: `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, HSTS (prod).
- [x] **S-WEB-5** Rate limits as in API.md §0.
- [x] **S-WEB-6** No stack traces in prod responses (generic 500 + `request_id`).
- [x] **S-WEB-7** `/docs` and `/redoc` disabled when `APP_ENV=prod`.

### 2.8 Secrets & configuration
- [x] **S-SEC-1** `.env` git-ignored; gitleaks in pre-commit and CI.
- [x] **S-SEC-2** Startup refuses placeholder secrets (`change-me…`) when `APP_ENV=prod`. *Verify:* test.
- [x] **S-SEC-3** Separate DB users per database; the app's MinIO user can only access its 4 buckets.
- [x] **S-SEC-4** Logs redact keys matching `password|secret|token|key|authorization`.

### 2.9 Infrastructure (Phase 24 cloud)
- [ ] **S-INF-1** In prod only Caddy publishes ports (80/443). Postgres, Prefect, MLflow and the MinIO console are internal or reachable via SSH tunnel only. *Verify:* `nmap` from outside. *Partly:* local rehearsal of `docker-compose.prod.yml`: 8000/8501/8100/9000/9001 refused, 5000/4200 only on 127.0.0.1; `nmap` on a VM not done: cloud is prepared, not deployed (decision 2026-12-20).
- [ ] **S-INF-2** HTTPS everywhere (Caddy automatic TLS). *Partly:* locally all four sites served over HTTPS (Caddy's internal CA) and HTTP redirects with 308; Let's Encrypt on a real domain not done: cloud is prepared, not deployed (decision 2026-12-20).
- [x] **S-INF-3** Containers non-root, `no-new-privileges`, `read_only` where possible. App images run as uid 10001; every service has `no-new-privileges`; the app services, MinIO and Prefect drop all capabilities (Caddy keeps only `NET_BIND_SERVICE`); `api`, `ui`, `serve` and `mlflow` have a read-only root with `/tmp` and the home folder in memory. The worker stays writable (job files can exceed memory); Postgres keeps its default capabilities (its entrypoint switches user). Verified: writes to `/app` are refused, and upload → plan → job → ZIP → deploy → predict → drift all pass on the hardened stack.
- [x] **S-INF-4** Base images pinned by digest; trivy shows no unfixed HIGH/CRITICAL. Every `FROM` and compose `image:` is pinned by digest and Dependabot updates them. trivy passes on all five images with `.trivyignore`, which lists the accepted advisories of §5 (starlette, pyarrow, pillow, MLflow server); `setuptools`/`wheel` from the base image are upgraded in each image. CI scans all five.
- [x] **S-INF-5** Off-VM backups encrypted. `scripts/backup.sh` writes a gpg archive to a public key (`BACKUP_GPG_RECIPIENT`); the private key stays off the VM. Round-trip tested with a throwaway key: no readable text in the archive, all files restored.

### 2.10 Dependencies & supply chain
- [ ] **S-DEP-1** Pinned requirements (hashes for prod images). *Open:* no lockfile with hashes yet (Phase 24).
- [ ] **S-DEP-2** pip-audit fails CI on known CVEs. *Partly:* `security.yml` fails on known CVEs except 14 accepted ones (§5); the workflow has not run on GitHub yet.
- [x] **S-DEP-3** Dependabot for pip, Docker and GitHub Actions.
- [x] **S-DEP-4** Actions pinned to commit SHAs; `permissions: contents: read` by default.

### 2.11 Privacy
- [x] **S-PRIV-1** Deleting datasets/jobs removes MinIO objects, drift reports and MLflow's copy of the models (the last with the daily cleanup). *Verify:* `test_cleanup.py`.
- [ ] **S-PRIV-2** Insight Agent payload has aggregates only. *Verify:* unit test on the payload. *Not applicable yet:* there is no Insight Agent; check again if one is added.
- [x] **S-PRIV-3** Prediction logs ≤ 30 days; audit events ≤ 180 days. The `cleanup` service runs `scripts/cleanup_storage.py` daily; it purges audit events (180 d), prediction logs (30 d) and refresh tokens (7 d). *Verify:* `test_cleanup.py`, `test_deployments.py`.
- [x] **S-PRIV-4** Report and model card include a personal-data handling note.

### 2.12 Logging & monitoring
- [x] **S-LOG-1** `audit_events` written for every event listed in DATABASE.md §2.13. All events of DATABASE.md §2.13 are recorded (`preset_save` was added in Phase 22, `deploy_create` and `api_key_rotate` in Phase 23).
- [ ] **S-LOG-2** Failed-login spikes are filterable in structured logs.

## 3. Tooling

| Tool | Where | Purpose |
|---|---|---|
| bandit, ruff `S` rules | pre-commit + CI | Python SAST |
| pip-audit | CI | Dependency CVEs |
| trivy | `security.yml` | Image CVEs |
| gitleaks | pre-commit + CI | Secrets in Git |
| OWASP ZAP baseline (optional) | Phase 22, manual | DAST on the running API |

```powershell
bandit -r src -c pyproject.toml
pip-audit -r requirements/base.txt
docker run --rm -v //var/run/docker.sock:/var/run/docker.sock aquasec/trivy image automl-forge-api:latest
```

## 4. Malicious fixtures (generated by `tests/malicious.py`, not committed)
- `renamed_exe.csv` (MZ header)
- `zip_bomb.xlsx`
- `billion_laughs.xlsx`
- `formula_injection.csv`
- `xss_columns.csv`
- `huge_columns.csv` (600 columns)
- `model.pkl`
- `jobconfig_unknown_fields.json`
- `jobconfig_out_of_range.json`
- `path_traversal_name` (used as the upload filename)

## 5. Accepted risks and open items (Phase 22)

| Item | Why it is open | Exposure | Closes with |
|---|---|---|---|
| starlette 0.46.2 (7 advisories) | `fastapi~=0.115` caps starlette below 0.47; a newer FastAPI breaks the Prefect server module that the test harness imports (`Body(min_items=)`) | The public API | FastAPI + Prefect + test-harness upgrade |
| pyarrow 17 (2 advisories: CVE-2026-25087, CVE-2026-111497) | the fixes (23.0.1 and 26.0.1) need NumPy 2; the stack is pinned to NumPy 1.26, and MLflow 2.17 needs pyarrow below 18 | Parquet parsing of user uploads. The critical one, in the Brotli decoder, is closed for uploads by S-UP-8 | NumPy 2 migration, MLflow 3.x |
| orjson 3.13.0 (4 advisories, no fixed version published) | pulled in by Prefect | Worker | an upstream fix |
| pillow 11.3 and streamlit 1.40 (about 57 advisories) | streamlit 1.40 pins pillow<12; the audit of `ui.txt` is report-only in CI | Dashboard container; it does not process uploaded images | a newer Streamlit |
| lightgbm 4.6.0 (CVE-2026-92786, no fixed version published) | out-of-bounds write when a crafted model file is used for SHAP; 4.7.0 is affected too | Worker and model server; they only load models the app trained, and model uploads are refused (S-UP-5) | an upstream fix |
| pillow 13.0.0 in `base.txt` (CVE-2026-137940, no fixed version published) | integer overflow crash in `ImageMath`; pulled in by other packages | API and worker; our code never calls `ImageMath` | an upstream fix |
| MLflow server 2.17 (21 advisories, 6 critical) | 3.x is a major upgrade of the tracking server and its database | Not reachable from outside: published on 127.0.0.1 only, in dev and prod (`test_compose.py`); only the API, worker, cleanup and model server talk to it | Upgrade the `mlflow` image to 3.x with a database migration |
| S-UP-7 parse timeout | no wall-clock limit on parsing; memory and size are bounded (row/column limits, 200 MB) | Worker CPU time | a subprocess with a timeout in `core/loaders.py` |
| S-INF-1…5, S-DEP-1, S-AZ-4 | Phase 23/24 | | |
| `security.yml`, Dependabot, gitleaks in CI | written, never run on GitHub | | first push |
| Rate limits | counters live in memory per worker process | Limits are about 2x looser in prod, which runs 2 workers | A shared store (Redis) before more workers or hosts. The client IP comes from `X-Forwarded-For` (`--proxy-headers`), which Caddy sets and the dashboard passes on when `BEHIND_PROXY` is set. Without a proxy anyone could write that header, so it is ignored and the dashboard's visitors share one sign-in limit |
| Account lockout | 5 wrong passwords lock an account for 15 minutes, whoever types them | Someone who knows an email address can keep its owner out | Accepted: the lock is what stops guessing one password from many addresses |

## 6. Sign-off

| Release | Reviewer | Date | All items ticked | Notes |
|---|---|---|---|---|
| v0.9.0-mvp | (pending) | | ☐ 2.1–2.5 ticked except S-UP-7, S-AZ-4 and S-DEP-1; see §5 | Phase 22 evidence: `tests/integration/test_security.py`, `test_cleanup.py`, `tests/unit/api/test_hardening.py` |
| v1.0.0 | | | ☐ | |
