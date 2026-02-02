# RAG chatbot image for Kubernetes GPU pods (e.g. NRP).
# Env vars (Supabase, Qdrant) must be set at runtime - not baked into the image.
# Uses python:3.10-slim (no apt-get) so build works on restricted Podman/HPC login nodes.
# GPU: CPU PyTorch in image; CUDA/driver from host at runtime via K8s + NVIDIA device plugin.
# Do NOT install CUDA wheels in the image - that breaks portability and fails on HPC build.

FROM python:3.10-slim

WORKDIR /app

# Install all dependencies from requirements.txt (torch from PyPI, no CUDA index)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY api.py config.py db.py models.py rag_engine.py judge_engine.py ./
COPY static/ ./static/

# Empty dirs for K8s volume mounts (data, storage, models)
RUN mkdir -p /app/data /app/storage /app/models

EXPOSE 8000

# Health check without curl (python -c works on slim)
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
