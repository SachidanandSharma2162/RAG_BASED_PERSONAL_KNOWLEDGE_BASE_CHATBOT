# app.py — Streamlit UI for the RAG Personal Knowledge Base Chatbot

import os
import time
import shutil
import tempfile
from pathlib import Path
from typing import List

import streamlit as st

from config import (
    APP_TITLE,
    APP_SUBTITLE,
    SUPPORTED_EXTENSIONS,
    UPLOAD_DIR,
    FAISS_INDEX_DIR,
    LLM_MODEL,
    EMBEDDING_MODEL,
)
from document_processor import process_documents, get_document_stats
from rag_engine import (
    add_documents_to_vectorstore,
    load_vectorstore,
    get_vectorstore,
    query,
    clear_index,
)


# ─────────────────────────────────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — Dark editorial theme
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500&display=swap');

/* Root */
:root {
    --bg: #0f0f0f;
    --surface: #1a1a1a;
    --border: #2e2e2e;
    --accent: #c8a96e;
    --accent2: #5f8fff;
    --text: #e8e4dc;
    --muted: #888;
    --success: #5aad7c;
    --danger: #e05a5a;
}

html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
}

[data-testid="stSidebar"] {
    background-color: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}

/* Headings */
h1, h2, h3 {
    font-family: 'Playfair Display', serif !important;
    color: var(--text) !important;
}

/* Buttons */
.stButton > button {
    background: var(--accent) !important;
    color: #0f0f0f !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    border: none !important;
    border-radius: 2px !important;
    padding: 0.5rem 1.2rem !important;
    transition: all 0.2s ease !important;
    letter-spacing: 0.05em !important;
}
.stButton > button:hover {
    background: #e0bf7e !important;
    transform: translateY(-1px) !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: var(--surface) !important;
    border: 1px dashed var(--border) !important;
    border-radius: 4px !important;
    padding: 1rem !important;
}

/* Chat messages */
.chat-message {
    padding: 1rem 1.2rem;
    margin: 0.5rem 0;
    border-radius: 4px;
    font-family: 'IBM Plex Sans', sans-serif;
    line-height: 1.6;
    font-size: 0.92rem;
}
.chat-user {
    background: #1e2433;
    border-left: 3px solid var(--accent2);
    color: var(--text);
}
.chat-assistant {
    background: #1e2519;
    border-left: 3px solid var(--success);
    color: var(--text);
}
.chat-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.1em;
    color: var(--muted);
    margin-bottom: 0.4rem;
    text-transform: uppercase;
}

/* Source badges */
.source-badge {
    display: inline-block;
    background: #1a1a2e;
    border: 1px solid #2e3a5e;
    color: var(--accent2);
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    padding: 0.15rem 0.5rem;
    border-radius: 2px;
    margin: 0.15rem;
}

/* Stats cards */
.stat-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 0.8rem 1rem;
    margin: 0.3rem 0;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.8rem;
}
.stat-label { color: var(--muted); font-size: 0.7rem; }
.stat-value { color: var(--accent); font-size: 1.1rem; font-weight: 500; }

/* Input */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    border-radius: 2px !important;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 1px var(--accent) !important;
}

/* Divider */
hr { border-color: var(--border) !important; }

/* Expander */
[data-testid="stExpander"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 4px !important;
}

/* Hide streamlit branding */
#MainMenu, footer, header { visibility: hidden; }

/* Title block */
.title-block {
    border-bottom: 1px solid var(--border);
    padding-bottom: 1rem;
    margin-bottom: 1.5rem;
}
.title-main {
    font-family: 'Playfair Display', serif;
    font-size: 2.2rem;
    color: var(--text);
    margin: 0;
}
.title-sub {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    color: var(--muted);
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-top: 0.3rem;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Session State
# ─────────────────────────────────────────────────────────────────────────────

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "index_loaded" not in st.session_state:
    # Try to load existing index on startup
    vs = load_vectorstore()
    st.session_state.index_loaded = vs is not None


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### 📚 Knowledge Base")
    st.markdown("---")

    # Model info
    st.markdown("**Models**")
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-label">Embeddings</div>
        <div style="color: #aaa; font-size: 0.75rem; margin-top: 2px;">all-MiniLM-L6-v2</div>
    </div>
    <div class="stat-card">
        <div class="stat-label">LLM</div>
        <div style="color: #aaa; font-size: 0.75rem; margin-top: 2px;">flan-t5-base</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Upload section
    st.markdown("**Upload Documents**")
    ext_str = ", ".join(SUPPORTED_EXTENSIONS)
    st.caption(f"Supported: {ext_str}")

    uploaded_files = st.file_uploader(
        "Drop files here",
        type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        if st.button("⚡ Index Documents", use_container_width=True):
            os.makedirs(UPLOAD_DIR, exist_ok=True)
            saved_paths = []

            with st.spinner("Saving files..."):
                for uf in uploaded_files:
                    dest = os.path.join(UPLOAD_DIR, uf.name)
                    with open(dest, "wb") as f:
                        f.write(uf.read())
                    saved_paths.append(dest)

            with st.spinner("Processing & chunking..."):
                docs = process_documents(saved_paths)

            if docs:
                with st.spinner("Building FAISS index..."):
                    add_documents_to_vectorstore(docs)

                stats = get_document_stats(docs)
                st.session_state.indexed_files.extend(
                    [uf.name for uf in uploaded_files]
                )
                st.session_state.index_loaded = True

                st.success(
                    f"✅ Indexed {stats['total_chunks']} chunks "
                    f"from {len(stats['documents'])} file(s)"
                )
            else:
                st.error("No content extracted. Check your files.")

    st.markdown("---")

    # Indexed files list
    if st.session_state.indexed_files:
        st.markdown("**Indexed Files**")
        for fname in set(st.session_state.indexed_files):
            ext = Path(fname).suffix.lower()
            icon = {"pdf": "📄", "txt": "📝", "md": "📋", "eml": "📧", "csv": "📊"}.get(
                ext.lstrip("."), "📁"
            )
            st.markdown(f"<span class='source-badge'>{icon} {fname}</span>", unsafe_allow_html=True)

    elif st.session_state.index_loaded:
        st.info("Index loaded from disk.")

    st.markdown("---")

    # Clear index
    if st.button("🗑️ Clear All Data", use_container_width=True):
        clear_index()
        if Path(UPLOAD_DIR).exists():
            shutil.rmtree(UPLOAD_DIR)
        st.session_state.chat_history = []
        st.session_state.indexed_files = []
        st.session_state.index_loaded = False
        st.success("Cleared.")
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Main Content
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="title-block">
    <div class="title-main">Personal Knowledge Base</div>
    <div class="title-sub">RAG · HuggingFace · FAISS · Semantic Search</div>
</div>
""", unsafe_allow_html=True)

# Status bar
col1, col2, col3 = st.columns(3)
with col1:
    status = "🟢 Ready" if st.session_state.index_loaded else "🔴 No Index"
    st.markdown(f"<div class='stat-card'><div class='stat-label'>Status</div><div class='stat-value'>{status}</div></div>", unsafe_allow_html=True)
with col2:
    doc_count = len(set(st.session_state.indexed_files))
    st.markdown(f"<div class='stat-card'><div class='stat-label'>Documents</div><div class='stat-value'>{doc_count}</div></div>", unsafe_allow_html=True)
with col3:
    qa_count = len([m for m in st.session_state.chat_history if m["role"] == "assistant"])
    st.markdown(f"<div class='stat-card'><div class='stat-label'>Queries</div><div class='stat-value'>{qa_count}</div></div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─── Chat Display ───────────────────────────────────────────────────────────

chat_container = st.container()

with chat_container:
    if not st.session_state.chat_history:
        st.markdown("""
        <div style="text-align:center; padding: 3rem 2rem; color: #555; font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem;">
            Upload documents in the sidebar, then ask anything.<br><br>
            <span style="color: #444;">Examples: "Summarize the main findings" · "What are the key dates?" · "Who is mentioned in the emails?"</span>
        </div>
        """, unsafe_allow_html=True)
    else:
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f"""
                <div class='chat-message chat-user'>
                    <div class='chat-label'>You</div>
                    {msg['content']}
                </div>
                """, unsafe_allow_html=True)
            else:
                answer = msg["content"]
                sources_html = ""
                if msg.get("sources"):
                    badges = "".join(
                        f"<span class='source-badge'>📄 {s}</span>"
                        for s in msg["sources"]
                    )
                    sources_html = f"<div style='margin-top:0.6rem;'><span style='font-family:IBM Plex Mono,monospace;font-size:0.65rem;color:#666;'>SOURCES: </span>{badges}</div>"

                st.markdown(f"""
                <div class='chat-message chat-assistant'>
                    <div class='chat-label'>Assistant</div>
                    {answer}
                    {sources_html}
                </div>
                """, unsafe_allow_html=True)

# ─── Input ───────────────────────────────────────────────────────────────────

st.markdown("<br>", unsafe_allow_html=True)

with st.form("chat_form", clear_on_submit=True):
    cols = st.columns([5, 1])
    with cols[0]:
        user_input = st.text_input(
            "Ask a question",
            placeholder="e.g. What are the key findings in the research paper?",
            label_visibility="collapsed",
        )
    with cols[1]:
        submitted = st.form_submit_button("Ask →", use_container_width=True)

if submitted and user_input.strip():
    if not st.session_state.index_loaded:
        st.warning("⚠️ Please upload and index documents first (use the sidebar).")
    else:
        # Add user message
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_input,
        })

        with st.spinner("🔍 Searching your knowledge base..."):
            answer, retrieved_docs = query(user_input)

        # Collect unique source names
        sources = list({
            doc.metadata.get("source", "unknown")
            for doc in retrieved_docs
        })

        # Add assistant response
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
        })

        # Show retrieved context in an expander
        if retrieved_docs:
            with st.expander(f"📎 Retrieved Context ({len(retrieved_docs)} chunks)"):
                for i, doc in enumerate(retrieved_docs):
                    src = doc.metadata.get("source", "unknown")
                    chunk_id = doc.metadata.get("chunk_id", "?")
                    st.markdown(
                        f"**[{i+1}] {src}** · chunk {chunk_id}\n\n"
                        f"```\n{doc.page_content[:400]}{'...' if len(doc.page_content) > 400 else ''}\n```"
                    )

        st.rerun()

# ─── Clear chat ──────────────────────────────────────────────────────────────

if st.session_state.chat_history:
    if st.button("🧹 Clear Chat", key="clear_chat"):
        st.session_state.chat_history = []
        st.rerun()