# Build from the project root: docker build -f backend/Dockerfile .
FROM python:3.11-slim

WORKDIR /app

# libgomp1 is required by scikit-learn and CatBoost, curl by the health check
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && apt-get clean

COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

ENV PYTHONPATH=/app PYTHONUNBUFFERED=1

# Download the retrieval models now so that the container starts without internet access
RUN python -c "from fastembed import TextEmbedding; from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='.cache/fastembed'); \
TextCrossEncoder('jinaai/jina-reranker-v1-tiny-en', cache_dir='.cache/fastembed')"

COPY . .

EXPOSE 8000
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
