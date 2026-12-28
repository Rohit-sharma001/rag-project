"""
app.py — Streamlit frontend for the Document RAG Assistant.

Features:
  - View all currently ingested documents (chunk count, origin, size, timestamp)
  - Preview indexed chunks of any document
  - Upload and ingest .pdf, .txt, .html, .htm files directly from the UI
  - Delete documents from ChromaDB (and uploaded files on disk)
  - Chat with citation-grounded RAG across all documents or a filtered subset
  - Optional batch ingestion from a server directory (backwards compatible)

Run locally:  streamlit run app.py
"""

import os
from urllib.parse import quote

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
SUPPORTED_TYPES = ["pdf", "txt", "html", "htm"]

st.set_page_config(page_title="Document RAG Assistant", page_icon="📚", layout="wide")


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def _format_size(num_bytes) -> str:
    if num_bytes is None:
        return "—"
    try:
        size = float(num_bytes)
    except (TypeError, ValueError):
        return "—"
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


def _format_timestamp(iso_ts) -> str:
    if not iso_ts:
        return "—"
    return str(iso_ts).replace("T", " ").replace("+00:00", " UTC")


def check_backend_health() -> bool:
    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=5)
        return resp.ok
    except Exception:  # noqa: BLE001
        return False


def fetch_documents():
    """Fetch ingested document list from the FastAPI backend."""
    try:
        resp = requests.get(f"{BACKEND_URL}/documents", timeout=20)
        resp.raise_for_status()
        data = resp.json()
        return data.get("documents", []), data.get("total_chunks", 0), None
    except Exception as e:  # noqa: BLE001
        return [], 0, str(e)


def fetch_document_preview(source_name: str, limit: int = 3):
    encoded = quote(source_name, safe="")
    resp = requests.get(f"{BACKEND_URL}/documents/{encoded}/preview", params={"limit": limit}, timeout=20)
    resp.raise_for_status()
    return resp.json().get("chunks", [])


def delete_document(source_name: str):
    encoded = quote(source_name, safe="")
    resp = requests.delete(f"{BACKEND_URL}/documents/{encoded}", timeout=30)
    resp.raise_for_status()
    return resp.json()


# ------------------------------------------------------------------
# Session state defaults
# ------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0
if "preview_source" not in st.session_state:
    st.session_state.preview_source = None
if "last_upload_report" not in st.session_state:
    st.session_state.last_upload_report = None

# Load current corpus snapshot once per rerun
backend_ok = check_backend_health()
docs, total_chunks, docs_error = fetch_documents() if backend_ok else ([], 0, "Backend is unreachable.")
doc_names = [d["source"] for d in docs]


# ------------------------------------------------------------------
# Sidebar — status, navigation, retrieval settings
# ------------------------------------------------------------------
with st.sidebar:
    st.header("📚 Knowledge Base")
    if backend_ok:
        st.success(f"Backend connected ({len(docs)} docs · {total_chunks} chunks)")
    else:
        st.error(f"Backend offline at `{BACKEND_URL}`")

    st.divider()
    st.header("⚙️ Retrieval Settings")
    top_k = st.slider("Chunks to retrieve (top_k)", min_value=1, max_value=10, value=4)
    selected_sources = st.multiselect(
        "Filter by document(s)",
        options=doc_names,
        default=[],
        placeholder="All ingested documents",
        help="Leave empty to retrieve from all ingested documents.",
    )
    show_eval = st.checkbox("Show quality scores", value=True)

    st.divider()
    if st.button("🧹 Clear chat history", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption(
        "Supported upload types: PDF, TXT, HTML. "
        "Re-uploading a file with the same name replaces its previous chunks."
    )


# ------------------------------------------------------------------
# Header & Top-level Page Switcher
# (Using st.radio instead of st.tabs so st.chat_input() stays cleanly
#  bound to the Chat view in Streamlit 1.39.)
# ------------------------------------------------------------------
st.title("📚 Document RAG Assistant")
st.caption("Upload documents, inspect your indexed knowledge base, and ask citation-grounded questions.")

page = st.radio(
    "View",
    options=["💬 Chat", "📂 Manage Documents"],
    horizontal=True,
    label_visibility="collapsed",
)


# ------------------------------------------------------------------
# View 1: Manage Documents (View + Upload + Preview + Delete)
# ------------------------------------------------------------------
if page == "📂 Manage Documents":
    c1, c2, c3 = st.columns(3)
    c1.metric("Ingested documents", len(docs))
    c2.metric("Total indexed chunks", total_chunks)
    c3.metric("Uploaded via UI", sum(1 for d in docs if d.get("origin") == "upload"))

    st.subheader("📤 Upload & Ingest Documents")
    uploaded_files = st.file_uploader(
        "Select one or more files to add to the vector store",
        type=SUPPORTED_TYPES,
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
    )

    upload_col, _ = st.columns([2, 3])
    with upload_col:
        if st.button(
            "Upload & Ingest",
            type="primary",
            use_container_width=True,
            disabled=(not uploaded_files or not backend_ok),
        ):
            with st.spinner("Uploading, chunking, embedding, and indexing..."):
                try:
                    payload = [
                        ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
                        for f in uploaded_files
                    ]
                    resp = requests.post(
                        f"{BACKEND_URL}/ingest/upload",
                        files=payload,
                        timeout=300,
                    )
                    resp.raise_for_status()
                    st.session_state.last_upload_report = resp.json()
                    st.session_state.uploader_key += 1  # reset file picker widget
                    st.rerun()
                except Exception as e:  # noqa: BLE001
                    st.error(f"Upload failed: {e}")

    # Show outcome of the most recent upload
    if st.session_state.last_upload_report:
        report = st.session_state.last_upload_report
        for item in report.get("results", []):
            status = item.get("status")
            src = item.get("source", "unknown")
            if status == "success":
                st.success(f"**{src}** — indexed `{item.get('chunks_added', 0)}` chunk(s).")
            else:
                detail = item.get("detail", status)
                st.warning(f"**{src}** — {detail}")
        if st.button("Dismiss upload summary"):
            st.session_state.last_upload_report = None
            st.rerun()

    st.divider()
    hdr_col, ref_col = st.columns([5, 1])
    hdr_col.subheader("📋 Ingested Documents")
    if ref_col.button("🔄 Refresh", use_container_width=True):
        st.rerun()

    if docs_error:
        st.error(f"Could not load document list: {docs_error}")
    elif not docs:
        st.info("No documents ingested yet. Upload files above or ingest a local folder below.")
    else:
        for doc in docs:
            src = doc["source"]
            origin = doc.get("origin", "directory")
            chunks = doc.get("chunks", 0)
            size_str = _format_size(doc.get("file_size_bytes"))
            ts_str = _format_timestamp(doc.get("ingested_at"))

            row = st.container(border=True)
            col_info, col_preview, col_delete = row.columns([6, 1.3, 1.2])
            col_info.markdown(
                f"**{src}**  \n"
                f"`{chunks} chunks` · `{origin}` · `{size_str}` · {ts_str}"
            )
            if col_preview.button("👁️ Preview", key=f"prev_{src}", use_container_width=True):
                if st.session_state.preview_source == src:
                    st.session_state.preview_source = None
                else:
                    st.session_state.preview_source = src
                st.rerun()
            if col_delete.button("🗑️ Delete", key=f"del_{src}", use_container_width=True):
                try:
                    delete_document(src)
                    if st.session_state.preview_source == src:
                        st.session_state.preview_source = None
                    st.toast(f"Deleted '{src}'")
                    st.rerun()
                except Exception as e:  # noqa: BLE001
                    st.error(f"Delete failed for '{src}': {e}")

            if st.session_state.preview_source == src:
                with row.expander(f"Indexed chunk preview — {src}", expanded=True):
                    try:
                        preview_chunks = fetch_document_preview(src, limit=3)
                        for ch in preview_chunks:
                            st.markdown(f"**chunk `{ch['chunk_id']}`**")
                            st.text(ch["content"])
                            st.divider()
                    except Exception as e:  # noqa: BLE001
                        st.error(f"Could not load preview: {e}")

    st.divider()
    with st.expander("Advanced: Ingest from a server directory"):
        ingest_dir = st.text_input("Directory path on the backend server", value="../data")
        if st.button("Ingest server directory", disabled=not backend_ok):
            with st.spinner("Scanning, chunking, and indexing directory..."):
                try:
                    resp = requests.post(
                        f"{BACKEND_URL}/ingest",
                        json={"directory": ingest_dir},
                        timeout=300,
                    )
                    resp.raise_for_status()
                    result = resp.json()
                    if result.get("status") == "success":
                        st.success(
                            f"Indexed {result['chunks_added']} chunk(s) from "
                            f"{result.get('files_ingested', result['source_documents'])} file(s)."
                        )
                        st.rerun()
                    else:
                        st.warning(f"No documents ingested from `{ingest_dir}`.")
                except Exception as e:  # noqa: BLE001
                    st.error(f"Ingestion failed: {e}")


# ------------------------------------------------------------------
# View 2: Chat / Retrieval
# ------------------------------------------------------------------
else:
    if not docs and backend_ok:
        st.info(
            "Your knowledge base is empty. Switch to **📂 Manage Documents** above "
            "to upload PDF, TXT, or HTML files before asking questions."
        )
    elif selected_sources:
        st.caption(f"Retrieval scope: {', '.join(selected_sources)}")
    elif docs:
        st.caption(f"Retrieval scope: all {len(docs)} ingested document(s)")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander(f"📎 {len(msg['sources'])} source chunk(s)"):
                    for s in msg["sources"]:
                        st.markdown(f"**{s['source']}** — chunk `{s['chunk_id']}`")
                        st.text(s["preview"])
                        st.divider()
                if msg.get("evaluation"):
                    ev = msg["evaluation"]
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Context precision", ev.get("context_precision", "—"))
                    c2.metric("Context relevance", ev.get("context_relevance", "—"))
                    c3.metric("Faithfulness (proxy)", ev.get("faithfulness_proxy", "—"))

    if question := st.chat_input("Ask a question about your ingested documents...", disabled=not backend_ok):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant chunks and generating a cited answer..."):
                try:
                    resp = requests.post(
                        f"{BACKEND_URL}/query",
                        json={
                            "question": question,
                            "top_k": top_k,
                            "evaluate": show_eval,
                            "sources": selected_sources or None,
                        },
                        timeout=120,
                    )
                    resp.raise_for_status()
                    data = resp.json()

                    st.markdown(data["answer"])

                    sources = data.get("sources", [])
                    if sources:
                        with st.expander(f"📎 {len(sources)} source chunk(s)"):
                            for s in sources:
                                st.markdown(f"**{s['source']}** — chunk `{s['chunk_id']}`")
                                st.text(s["preview"])
                                st.divider()

                    evaluation = data.get("evaluation")
                    if show_eval and evaluation:
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Context precision", evaluation.get("context_precision", "—"))
                        c2.metric("Context relevance", evaluation.get("context_relevance", "—"))
                        c3.metric("Faithfulness (proxy)", evaluation.get("faithfulness_proxy", "—"))

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": data["answer"],
                            "sources": sources,
                            "evaluation": evaluation,
                        }
                    )
                except Exception as e:  # noqa: BLE001
                    st.error(f"Query failed: {e}")
