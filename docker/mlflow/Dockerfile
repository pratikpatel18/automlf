FROM python:3.11-slim@sha256:d53230baf257e695b3d3096b8bfe47bb24ebde171eb74b9d3c5164cf017849cf
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN pip install "mlflow~=2.17.0" "sqlalchemy<2.1" psycopg2-binary boto3
RUN pip install --no-cache-dir -U "setuptools>=80" "wheel>=0.46.2"  # the base image's copies have known CVEs
RUN useradd --create-home --uid 10001 app
USER app
