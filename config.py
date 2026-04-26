# config.py — Central configuration for the RAG Knowledge Base

import os

# ─────────────────────────────────────────────
# HuggingFace Models (fully local, no API key)
# ─────────────────────────────────────────────

# Embedding model: fast, lightweight, great for semantic search
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# LLM for answer generation (runs locally via HuggingFace pipeline)
# Options (heavier = better quality):
#   "google/flan-t5-base"      → fast, low RAM (~1GB)
#   "google/flan-t5-large"     → better quality (~3GB)
#   "mistralai/Mistral-7B-Instruct-v0.2"  → best quality (needs GPU, ~14GB)
LLM_MODEL = "google/flan-t5-base"

# ─────────────────────────────────────────────
# RAG / Retrieval Settings
# ─────────────────────────────────────────────

CHUNK_SIZE = 500          # Characters per chunk
CHUNK_OVERLAP = 50        # Overlap between chunks for context continuity
TOP_K_RESULTS = 4         # Number of chunks to retrieve per query
MAX_NEW_TOKENS = 512      # Max tokens the LLM can generate

# ─────────────────────────────────────────────
# Storage Paths
# ─────────────────────────────────────────────

FAISS_INDEX_DIR = "faiss_index"       # Where FAISS vector store is saved
UPLOAD_DIR = "uploaded_docs"          # Temp folder for uploaded files

# ─────────────────────────────────────────────
# Supported File Types
# ─────────────────────────────────────────────

SUPPORTED_EXTENSIONS = [".pdf", ".txt", ".md", ".eml", ".csv"]

# ─────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────

APP_TITLE = "📚 Personal Knowledge Base"
APP_SUBTITLE = "Ask questions from your own documents"