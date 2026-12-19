FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONPATH=/app/src
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY requirements/ui.txt requirements/ui.txt
RUN pip install --retries 5 --timeout 30 -r requirements/ui.txt
# only the dashboard: it talks to the API over HTTP and imports none of the ML code
COPY src/automl_forge/__init__.py src/automl_forge/__init__.py
COPY src/automl_forge/ui src/automl_forge/ui
USER app
EXPOSE 8501
CMD ["streamlit", "run", "src/automl_forge/ui/Home.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
