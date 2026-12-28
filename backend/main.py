"""
main.py
--------
FastAPI backend exposing:
  GET    /health                   – liveness check
  GET    /documents                – list all ingested documents and chunk counts
  GET    /documents/{source}/preview – preview first chunks of an ingested document
  POST   /ingest                   – load + chunk + embed documents from a server directory
  POST   /ingest/upload            – upload and ingest .pdf/.txt/.html files from the UI
  DELETE /documents/{source}       – delete a document's chunks (and saved upload file)
  POST   /query                    – retrieve relevant chunks and generate a cited answer

Run locally:  uvicorn main:app --reload --port 8000
"""

import logging
import os
import tempfile
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag_engine import SUPPORTED_EXTENSIONS, UPLOAD_DIR, get_engine
from evaluation import evaluate_response

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("main")

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", 25))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

app = FastAPI(
    title="Document RAG Assistant API",
    description="Upload, inspect, manage, and query documents with citation-grounded Retrieval-Augmented Generation.",
    version="2.0.0",
)

# Allow the Streamlit frontend (different origin/port) to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _sanitize_filename(filename: str) -> str:
    """Validate and strip any path components to prevent path traversal."""
    if not filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    clean = os.path.basename(filename).strip()
    if not clean or clean in {".", ".."} or clean != filename.strip():
        raise HTTPException(status_code=400, detail=f"Invalid filename: {filename}")
    return clean


# ----------------------------------------------------------------------
# Schemas
# ----------------------------------------------------------------------
class IngestRequest(BaseModel):
    directory: Optional[str] = Field(
        default=None, description="Path to a directory of .pdf/.txt/.html files to ingest"
    )


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3)
    top_k: int = Field(default=4, ge=1, le=15)
    evaluate: bool = Field(default=True, description="Attach lightweight quality scores")
    sources: Optional[List[str]] = Field(
        default=None,
        description="Optional list of ingested filenames to filter retrieval to",
    )


class SourceChunk(BaseModel):
    source: str
    chunk_id: str | int
    preview: str


class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]
    evaluation: Optional[dict] = None


# ----------------------------------------------------------------------
# Endpoints
# ----------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/documents")
def list_documents():
    try:
        engine = get_engine()
        docs = engine.list_documents()
        return {
            "documents": docs,
            "total_documents": len(docs),
            "total_chunks": sum(d["chunks"] for d in docs),
        }
    except Exception as e:  # noqa: BLE001
        logger.exception("Failed to list documents")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/documents/{source:path}/preview")
def preview_document(source: str, limit: int = Query(default=3, ge=1, le=10)):
    safe_name = _sanitize_filename(source)
    try:
        engine = get_engine()
        chunks = engine.get_document_preview(safe_name, limit=limit)
        if not chunks:
            raise HTTPException(status_code=404, detail=f"Document '{safe_name}' not found")
        return {"source": safe_name, "chunks": chunks}
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        logger.exception("Failed to preview %s", safe_name)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest")
def ingest(req: IngestRequest):
    try:
        engine = get_engine()
        result = engine.ingest_documents(directory=req.directory)
        return result
    except Exception as e:  # noqa: BLE001
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/upload")
async def ingest_upload(files: List[UploadFile] = File(...)):
    """Upload one or more files (.pdf, .txt, .html, .htm), save them, and index into ChromaDB."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    engine = get_engine()
    results = []

    for upload in files:
        raw_name = upload.filename or ""
        safe_name = os.path.basename(raw_name).strip()
        ext = os.path.splitext(safe_name)[1].lower()

        if not safe_name or safe_name in {".", ".."} or ext not in SUPPORTED_EXTENSIONS:
            results.append({
                "source": raw_name or "(unnamed)",
                "status": "rejected",
                "chunks_added": 0,
                "detail": f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}.",
            })
            continue

        temp_path = None
        try:
            content = await upload.read()
            if not content:
                results.append({
                    "source": safe_name,
                    "status": "rejected",
                    "chunks_added": 0,
                    "detail": "Uploaded file is empty.",
                })
                continue

            if len(content) > MAX_UPLOAD_BYTES:
                results.append({
                    "source": safe_name,
                    "status": "rejected",
                    "chunks_added": 0,
                    "detail": f"File exceeds max size of {MAX_UPLOAD_MB} MB.",
                })
                continue

            # Write to a temp file first and only promote to UPLOAD_DIR once
            # ingestion succeeds, avoiding partial/corrupt files on disk.
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext, dir=UPLOAD_DIR) as tmp:
                tmp.write(content)
                temp_path = tmp.name

            res = engine.ingest_file(
                temp_path,
                source_name=safe_name,
                origin="upload",
                replace=True,
                file_size_bytes=len(content),
            )
            results.append(res)

            if res.get("status") == "success":
                dest_path = os.path.join(UPLOAD_DIR, safe_name)
                os.replace(temp_path, dest_path)
                temp_path = None
        except Exception as e:  # noqa: BLE001
            logger.exception("Failed to ingest uploaded file %s", safe_name)
            results.append({
                "source": safe_name,
                "status": "error",
                "chunks_added": 0,
                "detail": str(e),
            })
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    succeeded = sum(1 for r in results if r.get("status") == "success")
    return {
        "status": "success" if succeeded > 0 else "no_documents_ingested",
        "files_ingested": succeeded,
        "chunks_added": sum(r.get("chunks_added", 0) for r in results if r.get("status") == "success"),
        "results": results,
    }


@app.delete("/documents/{source:path}")
def delete_document(source: str):
    safe_name = _sanitize_filename(source)
    try:
        engine = get_engine()
        result = engine.delete_document(safe_name)

        upload_path = os.path.join(UPLOAD_DIR, safe_name)
        file_removed = False
        if os.path.isfile(upload_path):
            os.remove(upload_path)
            file_removed = True

        if result["status"] == "not_found" and not file_removed:
            raise HTTPException(status_code=404, detail=f"Document '{safe_name}' not found")

        result["file_removed"] = file_removed
        if result["status"] == "not_found" and file_removed:
            result["status"] = "deleted"
        return result
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        logger.exception("Failed to delete %s", safe_name)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    try:
        engine = get_engine()
        result = engine.query(req.question, top_k=req.top_k, sources=req.sources)

        evaluation = None
        if req.evaluate and result["retrieved_chunks"]:
            evaluation = evaluate_response(
                question=req.question,
                answer=result["answer"],
                retrieved_chunks=result["retrieved_chunks"],
                embeddings=engine.embeddings,
            )

        return QueryResponse(
            answer=result["answer"],
            sources=[SourceChunk(**s) for s in result["sources"]],
            evaluation=evaluation,
        )
    except Exception as e:  # noqa: BLE001
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=str(e))