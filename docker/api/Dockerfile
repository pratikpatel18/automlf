FROM python:3.11-slim@sha256:d53230baf257e695b3d3096b8bfe47bb24ebde171eb74b9d3c5164cf017849cf
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY requirements/base.txt requirements/base.txt
RUN pip install -r requirements/base.txt
COPY pyproject.toml README.md alembic.ini ./
COPY alembic ./alembic
COPY src ./src
COPY scripts ./scripts
COPY sample_data ./sample_data
RUN pip install --no-deps .
RUN pip install --no-cache-dir -U "setuptools>=80" "wheel>=0.46.2"  # the base image's copies have known CVEs
USER app
CMD ["uvicorn", "automl_forge.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
