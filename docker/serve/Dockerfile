FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY requirements/base.txt requirements/serve.txt requirements/
RUN pip install --retries 5 --timeout 30 -r requirements/serve.txt
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .
USER app
EXPOSE 8100
# one worker: the model cache lives in the process, a second worker would load every model twice
CMD ["uvicorn", "automl_forge.serve.app:app", "--host", "0.0.0.0", "--port", "8100"]
