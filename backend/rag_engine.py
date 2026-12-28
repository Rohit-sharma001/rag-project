"""
rag_engine.py
--------------
Core RAG logic: document loading, recursive chunking, embedding generation,
vector store management, and the retrieval-augmented answer chain.

Domain: public SEC 10-K / annual filings for real companies (Apple, Tesla,
Microsoft, etc.) — see backend/download_data.py to pull real filings from
SEC EDGAR (public, no API key required).
"""

import os
import glob
import hashlib
import logging
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
from bs4 import BeautifulSoup
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
# NOTE: langchain_chroma, langchain_huggingface, langchain_openai, langchain_groq
# are intentionally NOT imported here at module level. Each pulls in a heavy
# dependency (torch, chromadb's native deps, etc.) — importing them eagerly
# at app boot is what was causing an out-of-memory crash on Render's free
# 512MB instance before the server even finished starting. They're imported
# lazily inside the functions that actually use them instead.

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag_engine")

# ----------------------------------------------------------------------
# Config (all overridable via .env)
# ----------------------------------------------------------------------
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "huggingface")  # "huggingface" | "huggingface_api" | "openai"
HF_EMBEDDING_MODEL = os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
HF_TOKEN = os.getenv("HF_TOKEN", "")  # required only for "huggingface_api" (free at hf.co/settings/tokens)
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")  # "groq" | "ollama" | "openai"
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OPENAI_LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_store")
DATA_DIR = os.getenv("DATA_DIR", "../data")
UPLOAD_DIR = os.getenv("UPLOAD_DIR", os.path.join(DATA_DIR, "uploads"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))
COMPANY_LABEL = os.getenv("CORPUS_LABEL", "the ingested documents")

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".html", ".htm"}

CITATION_PROMPT = PromptTemplate(
    input_variables=["context", "question", "company_label"],
    template="""You are a precise document research assistant.
Answer the question using ONLY the CONTEXT below, which is drawn from {company_label}.

Rules:
1. Every factual claim must be followed by a citation in the form [Source: <file>, chunk <id>].
2. If the answer is not present in the context, respond exactly with:
   "I cannot find this in {company_label}."
   Do not guess or use outside knowledge.
3. Be concise and quote specific figures/terms where relevant.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER (with citations):""",
)


def _load_html_as_document(path: str) -> List[Document]:
    """Lightweight HTML -> plain text loader (avoids the heavy `unstructured` dependency)."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f.read(), "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    return [Document(page_content=text, metadata={"source": os.path.basename(path)})]


def _make_chunk_id(source_name: str, chunk_index: int) -> str:
    """Build a short, stable, ASCII-safe Chroma document ID per source+chunk."""
    digest = hashlib.sha1(source_name.encode("utf-8")).hexdigest()[:12]
    return f"{digest}::{chunk_index}"


class RAGEngine:
    """Encapsulates the full ingest -> embed -> store -> manage -> retrieve -> answer pipeline."""

    def __init__(self):
        self.embeddings = self._load_embeddings()
        self.vectorstore = self._load_or_init_vectorstore()
        self._llm = None

    @property
    def llm(self):
        if self._llm is None:
            self._llm = self._load_llm()
        return self._llm

    def _load_llm(self):
        if LLM_PROVIDER == "ollama":
            from langchain_ollama import ChatOllama
            logger.info("Using local Ollama model: %s", OLLAMA_MODEL)
            return ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)
        elif LLM_PROVIDER == "openai":
            from langchain_openai import ChatOpenAI
            logger.info("Using OpenAI model: %s", OPENAI_LLM_MODEL)
            return ChatOpenAI(model=OPENAI_LLM_MODEL, temperature=0)
        else:
            from langchain_groq import ChatGroq
            logger.info("Using Groq model: %s", GROQ_MODEL)
            return ChatGroq(model=GROQ_MODEL, temperature=0)

    # ------------------------------------------------------------------
    # Embeddings & Vector Store
    # ------------------------------------------------------------------
    def _load_embeddings(self):
        if EMBEDDING_PROVIDER == "openai":
            from langchain_openai import OpenAIEmbeddings
            logger.info("Using OpenAI embeddings: %s", OPENAI_EMBEDDING_MODEL)
            return OpenAIEmbeddings(model=OPENAI_EMBEDDING_MODEL)
        elif EMBEDDING_PROVIDER == "huggingface_api":
            # Lightweight: calls HuggingFace's free hosted Inference API over
            # HTTP instead of loading the model (and torch) locally. Ideal
            # for low-memory deployments like Render's free tier.
            from langchain_huggingface import HuggingFaceEndpointEmbeddings
            logger.info("Using HuggingFace Inference API embeddings: %s", HF_EMBEDDING_MODEL)
            return HuggingFaceEndpointEmbeddings(
                model=HF_EMBEDDING_MODEL,
                huggingfacehub_api_token=HF_TOKEN,
            )
        from langchain_huggingface import HuggingFaceEmbeddings
        logger.info("Using local HuggingFace embeddings: %s", HF_EMBEDDING_MODEL)
        return HuggingFaceEmbeddings(model_name=HF_EMBEDDING_MODEL)

    def _load_or_init_vectorstore(self):
        from langchain_chroma import Chroma
        os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
        return Chroma(
            collection_name="company_filings",
            embedding_function=self.embeddings,
            persist_directory=CHROMA_PERSIST_DIR,
        )

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------
    def _load_single_file(self, path: str, source_name: Optional[str] = None) -> List[Document]:
        ext = os.path.splitext(source_name or path)[1].lower()
        if ext == ".txt":
            loaded = TextLoader(path, encoding="utf-8", autodetect_encoding=True).load()
        elif ext == ".pdf":
            loaded = PyPDFLoader(path).load()
        elif ext in {".html", ".htm"}:
            loaded = _load_html_as_document(path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

        name = source_name or os.path.basename(path)
        for doc in loaded:
            doc.metadata["source"] = name
        logger.info("Loaded %s (%d pages/docs)", name, len(loaded))
        return loaded

    def ingest_file(
        self,
        path: str,
        source_name: Optional[str] = None,
        origin: str = "upload",
        replace: bool = True,
        file_size_bytes: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Load, chunk, and index a single file into ChromaDB with stable per-file IDs."""
        name = source_name or os.path.basename(path)
        raw_docs = self._load_single_file(path, source_name=name)
        if not raw_docs:
            return {"status": "empty", "source": name, "chunks_added": 0}

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(raw_docs)
        chunks = [c for c in chunks if c.page_content and c.page_content.strip()]
        if not chunks:
            return {
                "status": "no_text_extracted",
                "source": name,
                "chunks_added": 0,
                "detail": "No extractable text found (e.g., scanned/image-only PDF).",
            }

        # Only delete old chunks AFTER the new file has been parsed and split
        # successfully, so a bad re-upload won't wipe out an existing good doc.
        if replace:
            self.delete_document(name)

        ingested_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        size_bytes = file_size_bytes if file_size_bytes is not None else os.path.getsize(path)
        ids: List[str] = []
        for i, c in enumerate(chunks):
            c.metadata["source"] = name
            c.metadata["chunk_id"] = i
            c.metadata["origin"] = origin
            c.metadata["ingested_at"] = ingested_at
            c.metadata["file_size_bytes"] = size_bytes
            ids.append(_make_chunk_id(name, i))

        self.vectorstore.add_documents(chunks, ids=ids)
        # Note: langchain_chroma.Chroma auto-persists on write — no explicit
        # .persist() call needed (older langchain_community.vectorstores.Chroma
        # required one; this package doesn't).

        return {
            "status": "success",
            "source": name,
            "origin": origin,
            "source_documents": len(raw_docs),
            "chunks_added": len(chunks),
            "file_size_bytes": size_bytes,
            "ingested_at": ingested_at,
        }

    def ingest_documents(self, directory: Optional[str] = None) -> Dict[str, Any]:
        """Batch-ingest all supported files inside a server-side directory."""
        directory = directory or DATA_DIR
        file_paths: List[str] = []
        for ext in sorted(SUPPORTED_EXTENSIONS):
            file_paths.extend(glob.glob(os.path.join(directory, "**", f"*{ext}"), recursive=True))

        # Deduplicate while preserving deterministic order
        file_paths = sorted(set(file_paths))
        if not file_paths:
            return {"status": "no_documents_found", "directory": directory, "chunks_added": 0, "results": []}

        results: List[Dict[str, Any]] = []
        total_chunks = 0
        total_raw_docs = 0

        for path in file_paths:
            name = os.path.basename(path)
            try:
                res = self.ingest_file(path, source_name=name, origin="directory", replace=True)
                results.append(res)
                if res.get("status") == "success":
                    total_chunks += res.get("chunks_added", 0)
                    total_raw_docs += res.get("source_documents", 0)
            except Exception as e:  # noqa: BLE001
                logger.warning("Failed to load %s: %s", path, e)
                results.append({"status": "error", "source": name, "chunks_added": 0, "detail": str(e)})

        succeeded = sum(1 for r in results if r.get("status") == "success")
        return {
            "status": "success" if succeeded > 0 else "no_documents_ingested",
            "directory": directory,
            "source_documents": total_raw_docs,
            "files_ingested": succeeded,
            "chunks_added": total_chunks,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "results": results,
        }

    # ------------------------------------------------------------------
    # Document Management
    # ------------------------------------------------------------------
    def list_documents(self) -> List[Dict[str, Any]]:
        """Return one summary entry per unique ingested source document."""
        data = self.vectorstore._collection.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []

        by_source: Dict[str, Dict[str, Any]] = {}
        for meta in metadatas:
            if not meta:
                continue
            src = meta.get("source", "unknown")
            entry = by_source.get(src)
            if entry is None:
                entry = {
                    "source": src,
                    "chunks": 0,
                    "origin": meta.get("origin", "directory"),
                    "ingested_at": meta.get("ingested_at"),
                    "file_size_bytes": meta.get("file_size_bytes"),
                }
                by_source[src] = entry
            entry["chunks"] += 1
            if not entry["ingested_at"] and meta.get("ingested_at"):
                entry["ingested_at"] = meta.get("ingested_at")
            if entry["file_size_bytes"] is None and meta.get("file_size_bytes") is not None:
                entry["file_size_bytes"] = meta.get("file_size_bytes")

        return [by_source[k] for k in sorted(by_source)]

    def delete_document(self, source_name: str) -> Dict[str, Any]:
        """Delete all vector chunks belonging to `source_name` from ChromaDB."""
        existing = self.vectorstore._collection.get(where={"source": source_name}, include=[])
        removed = len(existing.get("ids") or [])
        if removed:
            self.vectorstore._collection.delete(where={"source": source_name})
        return {
            "status": "deleted" if removed else "not_found",
            "source": source_name,
            "chunks_removed": removed,
        }

    def get_document_preview(self, source_name: str, limit: int = 3) -> List[Dict[str, Any]]:
        """Return the first `limit` chunks of an ingested document for inspection."""
        data = self.vectorstore._collection.get(
            where={"source": source_name},
            include=["documents", "metadatas"],
        )
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []
        items = []
        for text, meta in zip(docs, metas):
            items.append({
                "chunk_id": (meta or {}).get("chunk_id", "?"),
                "content": text,
            })
        items.sort(key=lambda x: x["chunk_id"] if isinstance(x["chunk_id"], int) else 0)
        return items[:limit]

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------
    def query(
        self,
        question: str,
        top_k: int = 4,
        sources: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        total_chunks = self.vectorstore._collection.count()
        if total_chunks == 0:
            return {
                "answer": f"No documents have been ingested yet. Upload documents first to query {COMPANY_LABEL}.",
                "sources": [],
                "retrieved_chunks": [],
            }

        search_kwargs: Dict[str, Any] = {"k": min(top_k, total_chunks)}
        if sources:
            clean_sources = [s for s in sources if s]
            if len(clean_sources) == 1:
                search_kwargs["filter"] = {"source": clean_sources[0]}
            elif len(clean_sources) > 1:
                search_kwargs["filter"] = {"source": {"$in": clean_sources}}

        retriever = self.vectorstore.as_retriever(search_kwargs=search_kwargs)
        retrieved_docs: List[Document] = retriever.invoke(question)

        if not retrieved_docs:
            return {
                "answer": f"I cannot find this in {COMPANY_LABEL}.",
                "sources": [],
                "retrieved_chunks": [],
            }

        context = "\n\n".join(
            f"[{d.metadata.get('source', 'unknown')}, chunk {d.metadata.get('chunk_id', '?')}]\n{d.page_content}"
            for d in retrieved_docs
        )

        prompt = CITATION_PROMPT.format(
            context=context, question=question, company_label=COMPANY_LABEL
        )
        response = self.llm.invoke(prompt)
        answer = response.content if hasattr(response, "content") else str(response)

        source_items = [
            {
                "source": d.metadata.get("source", "unknown"),
                "chunk_id": d.metadata.get("chunk_id", "?"),
                "preview": d.page_content[:300],
            }
            for d in retrieved_docs
        ]

        return {
            "answer": answer,
            "sources": source_items,
            "retrieved_chunks": [d.page_content for d in retrieved_docs],
        }


# Singleton accessor so FastAPI doesn't reload the model on every request
_engine_instance = None


def get_engine() -> RAGEngine:
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = RAGEngine()
    return _engine_instance
