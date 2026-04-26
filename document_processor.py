# document_processor.py — Handles loading & chunking all document types

import os
import csv
import email
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_SIZE, CHUNK_OVERLAP, SUPPORTED_EXTENSIONS


# ─────────────────────────────────────────────────────────────────────────────
# Individual File Loaders
# ─────────────────────────────────────────────────────────────────────────────

def load_pdf(file_path: str) -> str:
    """Extract text from PDF using PyMuPDF (fitz)."""
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(file_path)
        text = ""
        for page_num, page in enumerate(doc):
            text += f"\n--- Page {page_num + 1} ---\n"
            text += page.get_text()
        doc.close()
        return text
    except ImportError:
        raise ImportError("PyMuPDF not installed. Run: pip install pymupdf")
    except Exception as e:
        raise RuntimeError(f"Failed to read PDF '{file_path}': {e}")


def load_txt(file_path: str) -> str:
    """Load plain text or markdown file."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def load_email(file_path: str) -> str:
    """Parse .eml email file and extract subject + body."""
    with open(file_path, "rb") as f:
        msg = email.message_from_bytes(f.read())

    subject = msg.get("Subject", "(No Subject)")
    sender = msg.get("From", "(Unknown Sender)")
    date = msg.get("Date", "(Unknown Date)")

    body = ""
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            if ctype == "text/plain":
                body += part.get_payload(decode=True).decode("utf-8", errors="ignore")
    else:
        body = msg.get_payload(decode=True).decode("utf-8", errors="ignore")

    return f"From: {sender}\nDate: {date}\nSubject: {subject}\n\n{body}"


def load_csv(file_path: str) -> str:
    """Convert CSV rows to readable text."""
    lines = []
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            lines.append(f"Row {i + 1}: " + " | ".join(f"{k}: {v}" for k, v in row.items()))
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Main Processor
# ─────────────────────────────────────────────────────────────────────────────

def load_document(file_path: str) -> str:
    """
    Dispatch to the correct loader based on file extension.
    Returns raw text content of the document.
    """
    ext = Path(file_path).suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    if ext == ".pdf":
        return load_pdf(file_path)
    elif ext in (".txt", ".md"):
        return load_txt(file_path)
    elif ext == ".eml":
        return load_email(file_path)
    elif ext == ".csv":
        return load_csv(file_path)
    else:
        return load_txt(file_path)  # fallback


def process_documents(file_paths: List[str]) -> List[Document]:
    """
    Load all documents and split into chunks.
    Returns a list of LangChain Document objects with metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_docs: List[Document] = []

    for file_path in file_paths:
        filename = Path(file_path).name
        print(f"  📄 Processing: {filename}")

        try:
            raw_text = load_document(file_path)
            if not raw_text.strip():
                print(f"  ⚠️  Empty content in {filename}, skipping.")
                continue

            chunks = splitter.split_text(raw_text)
            for i, chunk in enumerate(chunks):
                doc = Document(
                    page_content=chunk,
                    metadata={
                        "source": filename,
                        "chunk_id": i,
                        "file_path": file_path,
                        "total_chunks": len(chunks),
                    },
                )
                all_docs.append(doc)

            print(f"  ✅ {filename} → {len(chunks)} chunks")

        except Exception as e:
            print(f"  ❌ Error processing {filename}: {e}")
            continue

    return all_docs


def get_document_stats(docs: List[Document]) -> dict:
    """Return summary stats for a list of Document chunks."""
    sources = {}
    for doc in docs:
        src = doc.metadata.get("source", "unknown")
        sources[src] = sources.get(src, 0) + 1
    return {
        "total_chunks": len(docs),
        "documents": sources,
    }