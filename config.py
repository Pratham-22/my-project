# config.py
"""
Central configuration for your RAG + vector store + LlamaIndex service.
Supports Milvus (local/lite) or Qdrant Cloud via VECTOR_STORE.
"""

import os
from pathlib import Path


# Use env var for base dir (Docker/K8s friendly)
BASE_DIR = Path(os.environ.get("APP_BASE_DIR", os.path.dirname(__file__))).resolve()

# Directory where raw documents (.txt, .pdf) live
DATA_DIRECTORY = str(BASE_DIR / "data")

# Vector store: "milvus" or "qdrant"
VECTOR_STORE = os.environ.get("VECTOR_STORE", "milvus").lower().strip()

# Milvus (local / Milvus Lite)
MILVUS_URI = str(BASE_DIR / "milvus" / "milvus_lite.db")
MILVUS_TOKEN = None

# Qdrant Cloud (used when VECTOR_STORE == "qdrant")
QDRANT_URL = os.environ.get("QDRANT_URL", "")  # e.g. https://xxx-xxx.aws.cloud.qdrant.io:6333
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY", "")
QDRANT_COLLECTION = os.environ.get("QDRANT_COLLECTION", "llamaindex_documents")

# Directory where LlamaIndex persists index metadata
PERSIST_DIR = str(BASE_DIR / "storage")

# HuggingFace model cache (for K8s persistent volume)
HF_HOME = os.environ.get("HF_HOME", str(BASE_DIR / "models"))

# Ensure directories exist (they'll be created at runtime if missing)
os.makedirs(DATA_DIRECTORY, exist_ok=True)
if VECTOR_STORE == "milvus":
    os.makedirs(os.path.dirname(MILVUS_URI), exist_ok=True)
os.makedirs(PERSIST_DIR, exist_ok=True)
os.makedirs(HF_HOME, exist_ok=True)

# Set HF cache location
os.environ["HF_HOME"] = HF_HOME
os.environ["TRANSFORMERS_CACHE"] = HF_HOME


EMBEDDING_MODEL_NAME = "intfloat/e5-base-v2"

# Auto-detect GPU (K8s GPU pods)
try:
    import torch
    EMBEDDING_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    EMBEDDING_DEVICE = "cpu"

# Embedding dimension must match the model
EMBEDDING_DIM = 768


LLM_TYPE = "llama"  

ENABLE_JUDGE = False           # Toggle judge on/off
JUDGE_TIMEOUT_SECONDS = 30    # (future-proofing)
JUDGE_LOG_DIR = "judge_logs"

# Optional: use same LLM to refine RAG answer (clearer sentences, remove trailing junk)
ENABLE_REFINER = True

LLM_MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
JUDGE_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

LLM_CONTEXT_WINDOW = 8192  # Llama 3.1 8B supports 128K; 8K fits 5 chunks + prompt + response
LLM_MAX_NEW_TOKENS = 450  # Room for elaborative answers when user asks for detail
LLM_TEMPERATURE = 0.22  # Softer, more natural tone while staying factual
LLM_REPETITION_PENALTY = 1.35  # Reduce repetition without over-constraining
LLM_NO_REPEAT_NGRAM_SIZE = 4   # Prevents repeating same 4-word phrases

# Stop sequences to prevent verbose outputs
LLM_STOP_SEQUENCES = [
    "\n\n###",
    "\n\nNote:",
    "\n\nBest regards",
    "\n\nLet me know",
    "\n\nFeel free",
    "\n\nIf you have",
    "\n\nPlease let",
    "Step-by-step",
    "[Your Name]",
]

JUDGE_LOG_DIR = "judge_logs"

LLM_DEVICE_MAP = "auto"


CHUNK_SIZE = 512
CHUNK_OVERLAP = 64

# How many similar chunks to retrieve (more = richer context and more sources for elaborative answers)
TOP_K_RETRIEVAL = 8

# Verbose retrieval/response logs from LlamaIndex
VERBOSE = False

# If True, try to load PDFs via LlamaIndex PDFReader
LOAD_PDF_FILES = True