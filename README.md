# Ohio State RAG Assistant

RAG chatbot with FastAPI, LlamaIndex, Qdrant Cloud, and Supabase. For Kubernetes GPU pods (e.g. NRP).

---

## Push this repo to GitHub (Pratham-22)

1. **On GitHub:** Create a new repo at https://github.com/new  
   - Owner: **Pratham-22**  
   - Repository name: **rag_app** (or any name you like)  
   - Public, no README (this folder already has one)

2. **On your machine (from the `final_chatbot` folder):**
   ```bash
   cd /path/to/final_chatbot
   git init
   git add .
   git commit -m "RAG chatbot for K8s GPU pods"
   git branch -M main
   git remote add origin https://github.com/Pratham-22/rag_app.git
   git push -u origin main
   ```
   Use your repo name instead of `rag_app` if you chose a different one.  
   When prompted, use your GitHub username (Pratham-22) and a **Personal Access Token** as the password (not your GitHub password).

---

## Clone and build Docker locally

```bash
git clone https://github.com/Pratham-22/rag_app.git
cd rag_app
docker build -t pratham2210/rag_app:latest .
docker push pratham2210/rag_app:latest
```

Use the image `pratham2210/rag_app:latest` in Kubernetes; set env vars at runtime (see below).

## Environment variables (set at runtime, not in image)

| Variable | Description |
|----------|-------------|
| `DATABASE_URL` | Supabase PostgreSQL connection string |
| `QDRANT_URL` | Qdrant Cloud cluster URL |
| `QDRANT_API_KEY` | Qdrant Cloud API key |
| `VECTOR_STORE` | `qdrant` (optional, default) |
| `HF_HOME` | Path for model cache, e.g. `/app/models` (mount a PVC there in K8s) |

See `.env.example` for a template. Do not commit `.env`.

## Run locally (after cloning)

```bash
pip install -r requirements.txt
# Create .env with DATABASE_URL, QDRANT_URL, QDRANT_API_KEY
uvicorn api:app --host 0.0.0.0 --port 8000
```

## Kubernetes

See [KUBERNETES_DEPLOYMENT.md](KUBERNETES_DEPLOYMENT.md) for NRP/K8s deployment (Secrets, PVCs, Deployment, Service).
