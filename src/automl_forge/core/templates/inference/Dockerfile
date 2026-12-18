# Build from the folder that holds model/ and inference/:
#   docker build -f inference/Dockerfile -t my-model .   &&   docker run -p 8000:8000 my-model
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY inference/requirements.txt inference/requirements.txt
RUN pip install --no-cache-dir -r inference/requirements.txt fastapi "uvicorn[standard]"
COPY model model
COPY inference inference
WORKDIR /app/inference
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
