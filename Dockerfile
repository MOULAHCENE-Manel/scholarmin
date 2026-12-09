# Image unique pour tous les services (API, serveurs MCP, UI) : la commande change dans docker-compose.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    HOME=/home/app

RUN useradd --create-home --home-dir /home/app app \
    && mkdir -p /app/data && chown -R app:app /app
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# Pré-télécharge le modèle d'embeddings local de Chroma (all-MiniLM-L6-v2 ONNX) dans l'image.
USER app
RUN python -c "from chromadb.utils.embedding_functions import DefaultEmbeddingFunction as E; E()(['warmup'])"

COPY --chown=app:app src ./src

EXPOSE 8000 8001 8002 8501
CMD ["uvicorn", "scholarmind.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
