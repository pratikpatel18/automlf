FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 libpango-1.0-0 libpangoft2-1.0-0 libharfbuzz0b fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY requirements/base.txt requirements/base.txt
RUN pip install -r requirements/base.txt
COPY pyproject.toml README.md alembic.ini ./
COPY alembic ./alembic
COPY src ./src
RUN pip install --no-deps .
USER app
# Registers the work pool and deployment (idempotent), then waits for runs. Two jobs at a time.
CMD ["sh", "-c", "python -m automl_forge.orchestration.deploy && exec prefect worker start --pool ${PREFECT_WORK_POOL:-automl-pool} --type process --limit 2"]
