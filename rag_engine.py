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
    "If the answer is NOT in the context, reply with ONLY this exact sentence and nothing else: I don't have information about that.\n\n"
    "If the answer IS in the context, write 2-5 clear sentences. Put a full stop (period) at the end of each sentence. Use proper punctuation (commas, periods). "
    "Be direct and factual; include specific details (e.g. degrees, roles, projects) when they add value. "
    "Do NOT write 'Period.', 'Elaborate?', or 'etc.' at the end. Do NOT end with '...'. "
    "Do NOT add filler like 'which shows...' or 'especially considering...'. End with a single period.\n\n"
    "Context:\n{context_str}\n\n"
    "Question: {query_str}\n\n"
    "Answer: "
)

REFINER_PROMPT = (
    "You are a grammar and style checker. Rewrite the following answer so that it is grammatically correct and reads naturally. "
    "Keep all facts and meaning unchanged. Fix: grammar, verb tense, articles (a/an/the), subject-verb agreement, and word choice. "
    "Use full stops only at the end of complete sentences (2-4 sentences total). Do NOT add periods after random words or in the middle of a clause (e.g. not 'to. His' or 'where. He' or 'He. Also'). "
    "Remove: 'Period.', 'Elaborate?', filler, and trailing '...'. Output only the corrected answer, nothing else.\n\nAnswer to correct:\n{answer}\n\nCorrected answer:"
)


def _preview_text(text: str, max_len: int = 200) -> str:
    cleaned = " ".join(text.split())
    return cleaned[:max_len] + "..." if len(cleaned) > max_len else cleaned


def _format_source_preview(text: str, max_len: int = 220) -> str:
    """Format chunk text for sources panel: add line breaks, separate sections, readable snippet."""
    if not text:
        return ""
    import re
    # Normalize whitespace first
    t = " ".join(text.split())
    # Replace || with " | " so contact info etc. is readable
    t = re.sub(r"\s*\|\|\s*", " | ", t)
    # Add newline before common section headers so they don't run into previous line
    for label in ("EDUCATION", "EXPERIENCE", "PROJECTS", "SKILLS", "WORK ", "CONTACT", "The Ohio", "Master ", "Bachelor "):
        t = re.sub(r"(\s)(" + re.escape(label) + r")", r"\1\n\2", t, flags=re.IGNORECASE)
    # Add newline before bullet-like starts
    t = re.sub(r"\s+•\s+", "\n• ", t)
    t = re.sub(r"\s+-\s+([A-Z])", r"\n- \1", t)
    # Collapse multiple newlines to one, strip
    t = re.sub(r"\n+", "\n", t).strip()
    return (t[:max_len] + "...") if len(t) > max_len else t


def _clean_llm_response(text: str) -> str:
    """Clean LLM response: strip fluff, artifacts, cut ramble/source dumps, ensure one period."""
    if not text:
        return text
    
    import re
    
    result = text.strip()
    
    # Strip XML/artifact sequences (e.g. ]]>]]>, CDATA tails)
    result = re.sub(r'\s*\]\]\>(\s*\]\]\>)*\s*\.?\s*$', '', result)
    result = re.sub(r'\s*\]\]\>.*$', '', result, flags=re.DOTALL)
    result = result.strip()
    
    # Cut at ramble/sign-off phrases that often precede garbage
    ramble_cut = re.search(
        r'\b(so\s+let\s+us\s+move\s+forward|there\s+isn\'?t\s+much\s+left|anyway\s*\.{2,}|'
        r'moving\s+on\s+now|that\s+is\s+all\s+(?:for\s+)?(?:now|here)|not\s+much\s+else\s+to\s+say)',
        result, re.IGNORECASE
    )
    if ramble_cut and ramble_cut.start() > 20:
        result = result[:ramble_cut.start()].strip()

    # Strip trailing incomplete / meta phrases (e.g. "Etc Elaborate further please?")
    result = re.sub(
        r'\s*(?:Etc\.?|etc\.?)\s*(?:Elaborate\s+further\s*(?:please\s*)?\??|elaborate\s+further\s*(?:please\s*)?\??)\s*$',
        '', result, flags=re.IGNORECASE
    ).strip()
    result = re.sub(r'\s+Elaborate\s+further\s*(?:please\s*)?\??\s*$', '', result, flags=re.IGNORECASE).strip()
    # If the answer ends with a short meta question fragment (e.g. "Elaborate further?"), drop it
    if result and result.rstrip().endswith('?'):
        tail = result.rstrip()[-60:].strip()
        if re.search(r'\b(etc\.?|elaborate\s+further|please\s*\??)\s*$', tail, re.IGNORECASE):
            result = re.sub(r'\s*[.!?]\s*[^.!?]*\?\s*$', '.', result).strip()
            if result and result[-1] != '.':
                result = (result.rsplit('.', 1)[0].strip() + '.') if '.' in result else (result + '.')

    # Cut at artificial filler / run-on (e.g. "which shows strong...", "especially considering...")
    filler_cut = re.search(
        r'\s+(?:which\s+shows\s+(?:strong\s+)?(?:foundation\s+)?|especially\s+considering\s+|'
        r'indicating\s+accelerated\s+|throughout\s+(?:his|their|the)\s+(?:educational\s+)?journey\s+|'
        r'required\s+for\s+advanced\s+studies\s+|so\s+far\s*\.{2,})',
        result, re.IGNORECASE
    )
    if filler_cut and filler_cut.start() > 40:
        result = result[:filler_cut.start()].strip()
        # End at last complete sentence
        last_p = max(result.rfind('.'), result.rfind('!'), result.rfind('?'))
        if last_p > 20:
            result = result[:last_p + 1].strip()

    # Strip "Period." and "Elaborate?" anywhere (common artifacts)
    result = re.sub(r'\s*\.\s*[Pp]eriod\.?\s*[Ee]laborate\??\s*$', '.', result).strip()
    result = re.sub(r'\s+[Pp]eriod\.\s*$', '.', result).strip()
    result = re.sub(r'\s+[Ee]laborate\??\s*$', '.', result).strip()
    # Normalize trailing ellipses to single period
    result = re.sub(r'\s*\.{2,}\s*$', '.', result).strip()

    # Truncate at first long run of concatenated words (no space, 50+ chars) – keep prose before it
    long_run = re.search(r'(?<=[\s.])([a-zA-Z]{50,})', result)
    if long_run and long_run.start() > 30:
        result = result[:long_run.start()].strip()
        if result and result[-1] not in '.!?':
            result = result.rsplit('.', 1)[0].strip()
            if result:
                result = result + '.'
    
    # Hard cap length: keep first N chars ending at last sentence (allow elaborative answers)
    max_chars = 950
    if len(result) > max_chars:
        chunk = result[:max_chars]
        last_sent = max(chunk.rfind('.'), chunk.rfind('!'), chunk.rfind('?'))
        result = (chunk[:last_sent + 1].strip() if last_sent > max_chars // 2 else chunk.strip())
    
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
        # Artifacts and sign-offs
        r'\s*\]\]\>',
        r'\s+so\s+let\s+us\s+move\s+forward\b',
        r'\s+there\s+isn\'?t\s+much\s+left\b',
        r'\s+anyway\s*\.{2,}\s*$',
        r'\s+\.{2,}\s*$',
        # Artificial filler
        r'\s+which\s+shows\s+strong\b',
        r'\s+especially\s+considering\b',
        r'\s+indicating\s+accelerated\b',
        r'\s+throughout\s+(?:his|their|the)\s+(?:educational\s+)?journey\b',
        r'\s+required\s+for\s+advanced\s+studies\b',
        r'\s+Period\.\s*',
        r'\s+Elaborate\??\s*$',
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
    # Normalize multiple periods / ellipses in the middle to single period + space
    result = re.sub(r'\.\s*\.+\s*', '. ', result).strip()
    # Remove blunt sign-off "Period." at the end (soften tone)
    result = re.sub(r'\s+[Pp]eriod\.\s*$', '.', result).strip()
    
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

        # ---------------- Lazy load models ----------------
        self.embed_model = None
        self.llm = None
        self._models_loaded = False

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
            raise ValueError(
                "Only Qdrant vector store is supported. Set VECTOR_STORE=qdrant."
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

        if docs:
            self._ensure_models_loaded()
        index = (
            VectorStoreIndex.from_documents(docs, storage_context=storage)
            if docs
            else VectorStoreIndex.from_vector_store(vector_store, storage)
        )

        os.makedirs(self.persist_dir, exist_ok=True)
        index.storage_context.persist(self.persist_dir)
        return index

    def _ensure_models_loaded(self) -> None:
        if getattr(self, "_models_loaded", False):
            return

        print("[RagEngine] Lazy-loading embed + LLM models...")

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

        self._models_loaded = True
        print("[RagEngine] Models loaded")

    def _refine_answer(self, answer: str) -> Optional[str]:
        """Optional second LLM pass to polish formatting and remove trailing junk."""
        if not answer or not self.llm:
            return None
        try:
            prompt = REFINER_PROMPT.format(answer=answer)
            resp = self.llm.complete(prompt)
            out = getattr(resp, "text", None) or (getattr(resp, "message", None) and getattr(resp.message, "content", None))
            if out and isinstance(out, str):
                return out.strip()
        except Exception as e:
            print(f"[RagEngine] Refiner step failed: {e}")
        return None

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
        self._ensure_models_loaded()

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
        self._ensure_models_loaded()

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
        # Optional: second LLM pass to refine formatting and remove trailing junk
        if getattr(config, "ENABLE_REFINER", False) and cleaned_answer and cleaned_answer != NO_CONTEXT_REPLY:
            refined = self._refine_answer(cleaned_answer)
            if refined and len(refined) > 20 and len(refined) < len(cleaned_answer) * 2:
                cleaned_answer = _clean_llm_response(refined)
        result: Dict[str, Any] = {"answer": cleaned_answer}

        # ---------------- Sources ----------------
        if include_sources:
            result["sources"] = [
                {
                    "text": _format_source_preview(n.text),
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
        self._ensure_models_loaded()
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
        """Remove document from vector store and persist."""
        try:
            self.index.delete_ref_doc(str(doc_id), delete_from_docstore=True)
            self.index.storage_context.persist(self.persist_dir)
        except Exception as e:
            print(f"[RagEngine] Error deleting doc {doc_id}: {e}")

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