from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse, RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
import json
from fastapi.staticfiles import StaticFiles
from typing import Generator, Optional
from pydantic import BaseModel, Field, field_validator
import os
import shutil
import time
import logging

from db import SessionLocal, engine
from models import Base, User, DocumentRecord
from rag_engine import RagEngine

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Pydantic models for request validation
class CreateUserRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=100)

    @field_validator("username", mode="before")
    @classmethod
    def strip_username(cls, v: str) -> str:
        if isinstance(v, str):
            return v.strip()
        return v


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)

    @field_validator("question", mode="before")
    @classmethod
    def strip_question(cls, v: str) -> str:
        if isinstance(v, str):
            return v.strip()
        return v


app = FastAPI(
    title="RAG Chatbot API",
    description="Multi-user RAG chatbot with document upload and Q&A",
    version="1.0.0",
)

# CORS middleware (for future separate UI deployment)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- Health checks (K8s) ----------------
@app.get("/health")
def health():
    """Liveness probe - is the app running?"""
    return {"status": "ok"}


@app.get("/ready")
def ready():
    """Readiness probe - app can accept traffic; RAG loads on first query/upload."""
    try:
        with SessionLocal() as db:
            db.execute("SELECT 1")
        return {"status": "ready"}
    except Exception as e:
        logger.error(f"Readiness check failed: {e}")
        return JSONResponse(
            status_code=503,
            content={"status": "not ready", "reason": str(e)}
        )

# ---------------- Static Files ----------------
app.mount("/static", StaticFiles(directory="static"), name="static")


# ---------------- Pages ----------------
@app.get("/", response_class=HTMLResponse)
def login_page():
    """Login/welcome page"""
    with open("static/login.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/chat/{user_id}", response_class=HTMLResponse)
def chat_page(user_id: int):
    """Chat page for specific user"""
    # Verify user exists
    with SessionLocal() as db:
        user = db.query(User).filter_by(id=user_id).first()
        if not user:
            # Redirect to login if user not found
            return RedirectResponse(url="/", status_code=302)
    
    with open("static/chat.html", "r", encoding="utf-8") as f:
        return f.read()

# ---------------- DB ----------------
Base.metadata.create_all(bind=engine)

# ---------------- RAG (lazy load for K8s - no model load until first query/upload) ----------------
_rag: Optional[RagEngine] = None


def get_rag() -> RagEngine:
    """Create RagEngine on first use so pod startup stays light; models load on first query/upload."""
    global _rag
    if _rag is None:
        _rag = RagEngine()
    return _rag


# ---------------- Users ----------------
@app.get("/users")
def list_users():
    try:
        with SessionLocal() as db:
            return [u.as_dict() for u in db.query(User).all()]
    except Exception as e:
        logger.error(f"Failed to list users: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch users")


@app.post("/users")
def create_user(data: CreateUserRequest):
    try:
        with SessionLocal() as db:
            # Check if username already exists
            existing = db.query(User).filter_by(username=data.username).first()
            if existing:
                raise HTTPException(status_code=400, detail="Username already exists")
            
            u = User(username=data.username.strip())
            db.add(u)
            db.commit()
            db.refresh(u)
            return u.as_dict()
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to create user: {e}")
        raise HTTPException(status_code=500, detail="Failed to create user")


@app.delete("/users/{uid}")
def delete_user(uid: int):
    """Delete a user and all their documents (DB, files, vector store)."""
    try:
        with SessionLocal() as db:
            user = db.query(User).filter_by(id=uid).first()
            if not user:
                raise HTTPException(status_code=404, detail="User not found")

            docs = db.query(DocumentRecord).filter_by(user_id=uid).all()
            filepaths = [d.filepath for d in docs]
            doc_ids = [d.id for d in docs]

            for doc in docs:
                db.delete(doc)
            db.delete(user)
            db.commit()

        # Delete files from disk
        for filepath in filepaths:
            if filepath and os.path.exists(filepath):
                try:
                    os.remove(filepath)
                except Exception as e:
                    logger.warning(f"Failed to delete file {filepath}: {e}")

        # Remove user's data directory (catches orphaned files, empty dirs)
        user_data_dir = os.path.join("data", str(uid))
        if os.path.isdir(user_data_dir):
            try:
                shutil.rmtree(user_data_dir)
            except Exception as e:
                logger.warning(f"Failed to remove user data dir {user_data_dir}: {e}")

        # Delete from vector store
        for doc_id in doc_ids:
            try:
                get_rag().delete_document(doc_id)
            except Exception as e:
                logger.warning(f"Failed to delete document {doc_id} from vector store: {e}")

        return {"status": "ok", "deleted": uid}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete user {uid}: {e}")
        raise HTTPException(status_code=500, detail="Failed to delete user")


# ---------------- Documents ----------------
@app.get("/users/{uid}/db-documents")
def list_documents(uid: int):
    try:
        with SessionLocal() as db:
            docs = db.query(DocumentRecord).filter_by(user_id=uid).all()
            return [d.as_dict() for d in docs]
    except Exception as e:
        logger.error(f"Failed to list documents for user {uid}: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch documents")


@app.post("/users/{uid}/upload-document")
async def upload_document(uid: int, file: UploadFile = File(...)):
    # Validate file type
    allowed_types = {".pdf", ".txt"}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed_types:
        raise HTTPException(
            status_code=400, 
            detail=f"File type '{ext}' not allowed. Use: {', '.join(allowed_types)}"
        )

    try:
        os.makedirs(f"data/{uid}", exist_ok=True)
        path = f"data/{uid}/{file.filename}"

        with open(path, "wb") as f:
            f.write(await file.read())

        with SessionLocal() as db:
            doc = DocumentRecord(
                user_id=uid,
                filename=file.filename,
                filepath=path,
                filetype=ext.lstrip("."),
                embedded=False,
            )
            db.add(doc)
            db.commit()
            db.refresh(doc)
            doc_dict = doc.as_dict()
            doc_id = doc.id

        # Index document in RAG engine
        try:
            get_rag().add_document_from_path(path, uid, doc_id)
            with SessionLocal() as db:
                doc_record = db.query(DocumentRecord).filter_by(id=doc_id).first()
                if doc_record:
                    doc_record.embedded = True
                    db.commit()
                    doc_dict["embedded"] = True
        except Exception as e:
            logger.error(f"Failed to index document {doc_id}: {e}")
            # Document saved but not indexed - return partial success
            doc_dict["embedded"] = False
            doc_dict["index_error"] = str(e)

        return {"status": "ok", "document": doc_dict}
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to upload document: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@app.delete("/users/{uid}/documents/{doc_id}")
def delete_document(uid: int, doc_id: int):
    try:
        with SessionLocal() as db:
            doc = db.query(DocumentRecord).filter_by(id=doc_id, user_id=uid).first()
            if not doc:
                raise HTTPException(status_code=404, detail="Document not found")

            filepath = doc.filepath
            db.delete(doc)
            db.commit()

        # Delete file from disk
        if filepath and os.path.exists(filepath):
            try:
                os.remove(filepath)
            except Exception as e:
                logger.warning(f"Failed to delete file {filepath}: {e}")

        # Delete from vector store
        try:
            get_rag().delete_document(doc_id)
        except Exception as e:
            logger.warning(f"Failed to delete document {doc_id} from vector store: {e}")

        return {"status": "ok", "deleted": doc_id}
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete document {doc_id}: {e}")
        raise HTTPException(status_code=500, detail="Delete failed")


# ---------------- Streaming Query ----------------
@app.post("/users/{uid}/query-stream")
def query_stream(uid: int, payload: QueryRequest):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    def stream() -> Generator[str, None, None]:
        try:
            time.sleep(0.3)
            result = get_rag().answer(uid, question, include_sources=True)
            answer = result.get("answer", "")

            if not answer:
                yield "I couldn't find an answer to your question."
                return

            for i in range(0, len(answer), 40):
                yield answer[i:i+40]
                time.sleep(0.02)

            if "sources" in result and result["sources"]:
                yield "\n\n__SOURCES__\n"
                yield json.dumps(result["sources"])

        except Exception as e:
            logger.error(f"Query failed for user {uid}: {e}")
            yield f"Sorry, an error occurred while processing your question. Please try again."

    return StreamingResponse(stream(), media_type="text/plain")