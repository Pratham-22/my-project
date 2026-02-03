# RAG chatbot image for Kubernetes GPU pods (e.g. NRP).
# RAG chatbot image for Kubernetes GPU pods (NRP-compatible)
# Secrets (Supabase, Qdrant, HF) injected at runtime via K8s
# Built for linux/amd64
FROM python:3.10-slim

WORKDIR /app

# Install CPU-only PyTorch (portable, safe)
RUN pip install --no-cache-dir \
    torch==2.1.2 \
    --index-url https://download.pytorch.org/whl/cpu

# System deps (minimal)
RUN apt-get update && apt-get install -y \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Python deps (MUST NOT include torch)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code
COPY api.py config.py db.py models.py rag_engine.py judge_engine.py ./
COPY static/ ./static/

RUN mkdir -p /app/data /app/storage /app/models

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
