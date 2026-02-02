# Migrating from Milvus to Qdrant Cloud

This project supports both **Milvus** (local/Milvus Lite) and **Qdrant Cloud** as vector stores. You can switch via config or environment variables.

## 1. Install Qdrant dependencies

```bash
pip install llama-index-vector-stores-qdrant qdrant-client
```

## 2. Qdrant Cloud setup

1. Create a cluster at [Qdrant Cloud](https://cloud.qdrant.io/).
2. Create an API key in the cluster dashboard.
3. Note your cluster URL (e.g. `https://xxxx-xxxx.aws.cloud.qdrant.io:6333`).

## 3. Configure for Qdrant

**Option A – Environment variables (recommended for production):**

```bash
export VECTOR_STORE=qdrant
export QDRANT_URL="https://YOUR_CLUSTER_ID.aws.cloud.qdrant.io:6333"
export QDRANT_API_KEY="your-api-key"
export QDRANT_COLLECTION="llamaindex_documents"   # optional; default: llamaindex_documents
```

**Option B – Edit `config.py`:**

Set `VECTOR_STORE = "qdrant"` and either:

- Set `QDRANT_URL`, `QDRANT_API_KEY`, and optionally `QDRANT_COLLECTION` in `config.py`, or  
- Keep using env vars for secrets and only set `VECTOR_STORE` and `QDRANT_COLLECTION` in `config.py`.

## 4. Data migration (Milvus → Qdrant)

Vectors are not auto-migrated. After switching to Qdrant:

1. **Re-ingest documents**  
   Use your app’s “add document” flow (or equivalent) to upload the same files again. The RAG engine will index them into the Qdrant collection.

2. **Optional: rebuild index**  
   If you instantiate `RagEngine` with `rebuild_index=True`, the Qdrant collection is used from scratch and documents are loaded from the DB and re-indexed.

Your existing **document metadata** (e.g. in your SQL DB) is unchanged; only the vector store backend (Milvus → Qdrant) and re-indexing step are needed.

## 5. Switching back to Milvus

Set `VECTOR_STORE=milvus` (or remove/comment the Qdrant env vars and set `VECTOR_STORE = "milvus"` in `config.py`). The app will use `MILVUS_URI` and `MILVUS_TOKEN` again.

## Summary

| Setting           | Milvus (default) | Qdrant Cloud      |
|-------------------|-------------------|--------------------|
| `VECTOR_STORE`    | `milvus`          | `qdrant`           |
| URL / URI         | `MILVUS_URI`      | `QDRANT_URL`       |
| Auth              | `MILVUS_TOKEN`   | `QDRANT_API_KEY`   |
| Collection name   | `collection_name` (RagEngine) | `QDRANT_COLLECTION` |

After switching to Qdrant, re-add or re-index documents so vectors live in Qdrant Cloud.
