# rag_engine.py

import os
import shutil
import json
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime

import fitz
from sqlalchemy.orm import Session

from llama_index.core import (
    VectorStoreIndex,
    StorageContext,
    Settings,
    Document,
    load_index_from_storage,
)
from llama_index.core.prompts import PromptTemplate
from llama_index.vector_stores.milvus import MilvusVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.huggingface import HuggingFaceLLM
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.response_synthesizers import ResponseMode
from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter

import config
from db import SessionLocal
from models import DocumentRecord

# Optional judge import
if config.ENABLE_JUDGE:
    from judge_engine import FaithfulnessJudge


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

# Single prompt for SIMPLE_SUMMARIZE: one LLM call = one coherent prose answer
NO_CONTEXT_REPLY = "I don't have information about that."

TEXT_QA_TEMPLATE = (
    "Use ONLY the context below to answer the question.\n\n"
    "If the answer is NOT in the context, reply with ONLY this exact sentence and nothing else: I don't have information about that.\n"
    "Do NOT speculate, do NOT add examples (e.g. Pratham Books), do NOT explain why, do NOT say 'however' or 'since I am only supposed to'. Just that one sentence.\n\n"
    "If the answer IS in the context, write 2-4 short, plain sentences. No bullet points, no file names, no percentages. "
    "Start directly with the answer. No disclaimers, no sign-offs. End with a period.\n\n"
    "Context:\n{context_str}\n\n"
    "Question: {query_str}\n\n"
    "Answer: "
)


def _preview_text(text: str, max_len: int = 200) -> str:
    cleaned = " ".join(text.split())
    return cleaned[:max_len] + "..." if len(cleaned) > max_len else cleaned


def _clean_llm_response(text: str) -> str:
    """Clean LLM response: strip fluff, cut ramble/source dumps, ensure one period."""
    if not text:
        return text
    
    import re
    
    result = text.strip()
    
    # If LLM is saying "no context" / "not in document", replace with short standard reply
    no_context_phrases = [
        r"does not appear (?:anywhere|in)",
        r"no mention of",
        r"isn't present",
        r"not (?:in|mentioned in) the (?:context|provided|document)",
        r"nothing (?:available|found) regarding",
        r"unable to (?:share|provide)",
        r"unable provide",
        r"cannot provide",
        r"there'?s no mention",
        r"isn'?t (?:present|in) (?:here|the)",
        r"doesn'?t (?:appear|exist)",
        r"not (?:present|found) (?:in|in the)",
        r"absent (?:from|in)",
        r"without (?:more )?specific details",
        r"don'?t (?:have|know) (?:any )?(?:information|specific reference) (?:about|regarding|present)",
        r"no (?:information|context|mention|specific reference) (?:about|for|in)",
        r"outside (?:the )?(?:scope|context)",
        r"final corrected version",
        r"revised version",
        r"correct answer",
        r"should look something similar to",
        r"lack thereof",
        r"insufficient knowledge",
        r"reflect(?:ing)? lack",
        r"absence (?:confirmation|thereof)",
        r"unable to determine",
        r"don'?t have enough information",
        r"however since (?:we were asked|i was asked)",
        r"response should simply reflect lack",
        r"unable provide accurate",
    ]
    lower = result.lower()
    for pat in no_context_phrases:
        if re.search(pat, lower):
            return NO_CONTEXT_REPLY
    
    # Strip leading "Based on..." / "According to..." fluff (case-insensitive)
    lead_pattern = re.compile(
        r"^(Based on (?:the|this) (?:resume-like )?(?:context|document|information provided|provided context)[.,]?\s*"
        r"|According to (?:the|this) (?:context|document)[.,]?\s*)+",
        re.IGNORECASE,
    )
    result = lead_pattern.sub("", result).strip()
    
    # Truncate at verbose/ramble/source-dump patterns (keep only plain prose)
    stop_patterns = [
        r'\n\s*#{1,4}\s',
        r'\n\s*\*\s',
        r'\s*[•]\s*',  # bullet character
        r'\n\s*[•]\s*',
        r'\s*\(\d+\.\d+%\)',  # (79.5%) style in answer
        r'\s+\d+\.\d+%\s*\)',  # 79.5%) 
        r'\.pdf\s+[\d\(]',  # filename.pdf 79 or filename.pdf (
        r'\n\s*\d+\.\s',
        r'\bNote\s*:',
        r'\bBest regards',
        r'\bLet me know',
        r'\bFeel free',
        r'\bIf you have',
        r'\bPlease let',
        r'\bStep-by-step',
        r'\[Your Name\]',
        r'\bUser Input:',
        r'\bPlease Feel Free',
        r'\bHere Are Some',
        r'\bPost Turnover',
        r'\bPre-Turnover',
        # Ramble / disclaimer cutoffs
        r'\s+year unknown\b',
        r'\s+but presumably\b',
        r'\s+However\s+based\b',
        r'\s+However\s+one\s+can\b',
        r"\s+there isn't enough\b",
        r"\s+isn't enough info\b",
        r'\s+without additional\b',
        r'\s+purely speculative\b',
        r'\s+inference\s+',
        r'\s+Unfortunately\b',
        r'\s+respectfully\b',
        r'\s+adhering\b',
        r'\s+constraints\b',
        r'\s+diligence\b',
        r'\s+throughout entire\b',
        r'\s+under circumstances\b',
        r'\s+scenario unfolded\b',
        r'\s+participants involved\b',
        r'\s+demonstrated commitment\b',
        r'\s+additional details\b',
        r'\s+cannot accurately\b',
        r'\s+outside your question\b',
        r'\s+lacking concrete\b',
        r'\s+suffice answering\b',
        r'\s+response format\b',
        r'\s+according (?:to )?instructions\b',
        r'\s+maintained utmost\b',
        r'\s+shared understanding\b',
        r'\s+communication protocols\b',
        r'\s+respecting boundaries\b',
        r'\s+promoting growth\b',
        r'\s+spirit cooperation\b',
        r'\s+lasting meaningful\b',
        r'\s+nurtured cultivated\b',
        # Repetitive filler / ramble tail
        r'\s+earlier today\b',
        r'\s+now again\b',
        r'\s+hereafter\b',
        r'\s+forevermore\b',
        r'\s+without doubt whatsoever\b',
        r'\s+ever amen\b',
        r'\s+someday somehow\b',
        r'\s+eventually hopefully\b',
        r'\s+quite likely indeed\b',
        r'\s+very truly actually\b',
        r'\s+absolutely undoubtedly\b',
        r'\s+In addition there are links provided within each reference\b',
        r'\s+indicating they were peer reviewed\b',
        r'\s+hence validating their credibility\b',
        r'\s+further supporting claim above mentioned\b',
    ]
    
    earliest_pos = len(result)
    for pattern in stop_patterns:
        match = re.search(pattern, result, re.IGNORECASE)
        if match and match.start() < earliest_pos and match.start() > 15:
            earliest_pos = match.start()
    
    if earliest_pos < len(result):
        result = result[:earliest_pos].strip()
    
    # Remove repeated sentences
    sentences = re.split(r'(?<=[.!?])\s+', result)
    seen = set()
    unique = []
    for s in sentences:
        key = s[:50].lower().strip()
        if key and key not in seen:
            seen.add(key)
            unique.append(s)
    result = ' '.join(unique)
    
    result = re.sub(r'\s+', ' ', result).strip()
    
    # Ensure ends with exactly one period
    if result:
        last_p = max(result.rfind('.'), result.rfind('!'), result.rfind('?'))
        if last_p >= 0:
            result = result[:last_p + 1]
        if result and result[-1] not in '.!?':
            result = result.rstrip(',').rstrip()
            if result:
                result = result + '.'
    
    return result


# ------------------------------------------------------------------
# RAG Engine
# ------------------------------------------------------------------

class RagEngine:
    """
    Multi-user RAG engine with optional Faithfulness Judge
    """

    def __init__(
        self,
        collection_name: str = "llamaindex_documents",
        persist_dir: Optional[str] = None,
        rebuild_index: bool = False,
    ):
        self.collection_name = collection_name
        self.persist_dir = str(Path(persist_dir or config.PERSIST_DIR).resolve())
        self.rebuild_index = rebuild_index

        print(f"[RagEngine] persist_dir = {self.persist_dir}")

        # ---------------- Embeddings ----------------
        self.embed_model = HuggingFaceEmbedding(
            model_name=config.EMBEDDING_MODEL_NAME,
            device=config.EMBEDDING_DEVICE,
        )

        # ---------------- Generator LLM ----------------
        self.llm = HuggingFaceLLM(
            model_name=config.LLM_MODEL_NAME,
            tokenizer_name=config.LLM_MODEL_NAME,
            context_window=config.LLM_CONTEXT_WINDOW,
            max_new_tokens=config.LLM_MAX_NEW_TOKENS,
            generate_kwargs={
                "temperature": config.LLM_TEMPERATURE,
                "repetition_penalty": config.LLM_REPETITION_PENALTY,
                "no_repeat_ngram_size": config.LLM_NO_REPEAT_NGRAM_SIZE,
                "do_sample": config.LLM_TEMPERATURE > 0,
            },
            device_map=config.LLM_DEVICE_MAP,
        )

        Settings.embed_model = self.embed_model
        Settings.llm = self.llm
        Settings.chunk_size = config.CHUNK_SIZE
        Settings.chunk_overlap = config.CHUNK_OVERLAP

        # ---------------- Index ----------------
        self.index = self._initialize_index()

        # ---------------- Judge (optional) ----------------
        self.judge = None
        if config.ENABLE_JUDGE:
            self.judge = FaithfulnessJudge()
            print("[RagEngine] Faithfulness judge ENABLED")
        else:
            print("[RagEngine] Faithfulness judge DISABLED")

        print("[RagEngine] Ready")

    # ------------------------------------------------------------------
    # Index initialization
    # ------------------------------------------------------------------

    def _initialize_index(self) -> VectorStoreIndex:
        if config.VECTOR_STORE == "qdrant":
            from llama_index.vector_stores.qdrant import QdrantVectorStore
            from qdrant_client.http.models import PayloadSchemaType

            if not config.QDRANT_URL or not config.QDRANT_API_KEY:
                raise ValueError(
                    "Qdrant Cloud requires QDRANT_URL and QDRANT_API_KEY in config or env."
                )
            collection = config.QDRANT_COLLECTION or self.collection_name
            vector_store = QdrantVectorStore(
                url=config.QDRANT_URL,
                api_key=config.QDRANT_API_KEY,
                collection_name=collection,
                payload_indexes=[
                    {"field_name": "user_id", "field_schema": PayloadSchemaType.KEYWORD},
                ],
            )
            # Ensure user_id index exists on existing collections (no-op if already present)
            try:
                vector_store.client.create_payload_index(
                    collection_name=collection,
                    field_name="user_id",
                    field_schema=PayloadSchemaType.KEYWORD,
                )
            except Exception:
                pass  # index may already exist
        else:
            milvus_uri = config.MILVUS_URI
            if milvus_uri.endswith(".db"):
                milvus_uri = str(Path(milvus_uri).resolve())

            vector_store = MilvusVectorStore(
                uri=milvus_uri,
                token=config.MILVUS_TOKEN or None,
                collection_name=self.collection_name,
                dim=config.EMBEDDING_DIM,
                overwrite=self.rebuild_index,
            )

        if self.rebuild_index and os.path.exists(self.persist_dir):
            shutil.rmtree(self.persist_dir, ignore_errors=True)

        if not self.rebuild_index and os.path.exists(self.persist_dir):
            try:
                storage = StorageContext.from_defaults(
                    vector_store=vector_store,
                    persist_dir=self.persist_dir,
                )
                return load_index_from_storage(storage)
            except Exception:
                pass

        docs = self._load_documents_from_db()
        storage = StorageContext.from_defaults(vector_store=vector_store)

        index = (
            VectorStoreIndex.from_documents(docs, storage_context=storage)
            if docs
            else VectorStoreIndex.from_vector_store(vector_store, storage)
        )

        os.makedirs(self.persist_dir, exist_ok=True)
        index.storage_context.persist(self.persist_dir)
        return index

    # ------------------------------------------------------------------
    # DB loading
    # ------------------------------------------------------------------
    def stream_answer(
        self,
        user_id: int,
        question: str,
        ):
        """
        Stream answer tokens for a given user + question.
        Intended for FastAPI StreamingResponse.
        """

        filters = MetadataFilters(
            filters=[ExactMatchFilter(key="user_id", value=str(user_id))]
        )

        retriever = VectorIndexRetriever(
            index=self.index,
            similarity_top_k=config.TOP_K_RETRIEVAL,
            filters=filters,
        )

        query_engine = RetrieverQueryEngine.from_args(
            retriever=retriever,
            response_mode=ResponseMode.SIMPLE_SUMMARIZE,
            text_qa_template=PromptTemplate(TEXT_QA_TEMPLATE),
            streaming=True,
        )

        response = query_engine.query(question)

        # LlamaIndex streaming interface
        for token in response.response_gen:
            yield token
            
    def _load_documents_from_db(self) -> List[Document]:
        session: Session = SessionLocal()
        try:
            records = session.query(DocumentRecord).all()
        finally:
            session.close()

        docs = []
        for rec in records:
            path = Path(rec.filepath)
            if not path.exists():
                continue

            text = self._extract_text(path)
            if not text:
                continue

            docs.append(
                Document(
                    text=text,
                    metadata={
                        "user_id": str(rec.user_id),
                        "doc_id": str(rec.id),
                        "source": rec.filename,
                        "file_path": str(path),
                    },
                )
            )
        return docs

    def _extract_text(self, path: Path) -> str:
        if path.suffix.lower() == ".txt":
            return path.read_text(encoding="utf-8", errors="ignore")

        if path.suffix.lower() == ".pdf":
            try:
                pdf = fitz.open(path)
                return "\n\n".join(p.get_text() for p in pdf).strip()
            except Exception:
                return ""

        return ""

    # ------------------------------------------------------------------
    # Judge logging (isolated)
    # ------------------------------------------------------------------

    def _save_judge_result(
        self,
        user_id: int,
        question: str,
        judge_result: Dict[str, Any],
    ):
        base_dir = Path(config.JUDGE_LOG_DIR) / f"user_{user_id}"
        base_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.utcnow().isoformat(timespec="seconds").replace(":", "-")
        file_path = base_dir / f"judge_{ts}.json"

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "user_id": user_id,
                    "question": question,
                    "judge": judge_result,
                },
                f,
                indent=2,
            )

        print(f"[Judge] Saved → {file_path}")

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def answer(
        self,
        user_id: int,
        question: str,
        include_sources: bool = True,
    ) -> Dict[str, Any]:

        filters = MetadataFilters(
            filters=[ExactMatchFilter(key="user_id", value=str(user_id))]
        )

        retriever = VectorIndexRetriever(
            index=self.index,
            similarity_top_k=config.TOP_K_RETRIEVAL,
            filters=filters,
        )

        query_engine = RetrieverQueryEngine.from_args(
            retriever=retriever,
            response_mode=ResponseMode.SIMPLE_SUMMARIZE,
            text_qa_template=PromptTemplate(TEXT_QA_TEMPLATE),
        )

        response = query_engine.query(question)

        # Clean the response to remove verbose/template artifacts
        raw_answer = str(response)
        cleaned_answer = _clean_llm_response(raw_answer)
        result: Dict[str, Any] = {"answer": cleaned_answer}

        # ---------------- Sources ----------------
        if include_sources:
            result["sources"] = [
                {
                    "text": _preview_text(n.text),
                    "source": n.metadata.get("source", "Unknown"),
                    "score": getattr(n, "score", None),
                }
                for n in getattr(response, "source_nodes", [])
            ]

        # ---------------- Judge (optional) ----------------
        if self.judge:
            retrieved_chunks = [
                n.text[:1500]
                for n in getattr(response, "source_nodes", [])[:3]
            ]

            print("[Judge] Evaluating answer...")
            judge_result = self.judge.judge(
                question=question,
                retrieved_chunks=retrieved_chunks,
                answer=str(response),
            )
            self._save_judge_result(user_id, question, judge_result)
            result["judge"] = judge_result

        return result

    # ------------------------------------------------------------------
    # Incremental insert
    # ------------------------------------------------------------------

    def add_document_from_path(self, file_path: str, user_id: int, doc_id: int):
        path = Path(file_path)
        if not path.exists():
            return

        text = self._extract_text(path)
        if not text:
            return

        doc = Document(
            id_=str(doc_id),
            text=text,
            metadata={
                "user_id": str(user_id),
                "doc_id": str(doc_id),
                "source": path.name,
                "file_path": str(path),
            },
        )

        try:
            self.index.insert(doc)
        except AttributeError:
            self.index = VectorStoreIndex.from_documents(
                [doc],
                storage_context=self.index.storage_context,
            )

        self.index.storage_context.persist(self.persist_dir)

    def delete_document(self, doc_id: int) -> None:
        """Remove document from Milvus vector store and persist."""
        try:
            self.index.delete_ref_doc(str(doc_id), delete_from_docstore=True)
            self.index.storage_context.persist(self.persist_dir)
        except Exception as e:
            print(f"[RagEngine] Error deleting doc {doc_id} from Milvus: {e}")

    def list_sources(self, user_id: Optional[int] = None) -> List[str]:
        """
        Return a list of distinct sources stored in the docstore,
        optionally filtered by user_id.
        """
        sources = set()
        try:
            docstore = getattr(self.index, "docstore", None)
            if docstore is None:
                docstore = getattr(self.index.storage_context, "docstore", None)

            if docstore is None:
                print("[RagEngine] No docstore found on index or storage_context.")
                return []

            # Common SimpleDocumentStore pattern
            if hasattr(docstore, "docs"):
                iterable = docstore.docs.values()
            elif hasattr(docstore, "get_all_documents"):
                all_docs = docstore.get_all_documents()
                iterable = all_docs.values() if isinstance(all_docs, dict) else all_docs
            else:
                print("[RagEngine] Unsupported docstore structure.")
                return []

            for d in iterable:
                meta = getattr(d, "metadata", {}) or {}
                uid = meta.get("user_id")
                if user_id is not None and uid != str(user_id):
                    continue

                src = (
                    meta.get("source")
                    or meta.get("file_path")
                    or meta.get("file_name")
                )
                if src:
                    sources.add(src)

        except Exception as e:
            print(f"[RagEngine] Error listing sources: {e}")

        return sorted(sources)