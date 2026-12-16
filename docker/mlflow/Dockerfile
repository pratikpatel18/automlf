FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN pip install "mlflow~=2.17.0" "sqlalchemy<2.1" psycopg2-binary boto3
RUN useradd --create-home --uid 10001 app
USER app
