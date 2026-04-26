# rag_engine.py — Core RAG pipeline: Embeddings + FAISS + HuggingFace LLM

import os
import torch
from pathlib import Path
from typing import List, Tuple, Optional

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

from config import (
    EMBEDDING_MODEL,
    LLM_MODEL,
    FAISS_INDEX_DIR,
    TOP_K_RESULTS,
    MAX_NEW_TOKENS,
)


# ─────────────────────────────────────────────────────────────────────────────
# Singleton caches (avoid reloading models on every call)
# ─────────────────────────────────────────────────────────────────────────────

_embeddings = None
_llm_pipeline = None
_vectorstore = None


def get_embeddings() -> HuggingFaceEmbeddings:
    """Load HuggingFace sentence-transformer embeddings (cached)."""
    global _embeddings
    if _embeddings is None:
        print(f"🔄 Loading embedding model: {EMBEDDING_MODEL}")
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        print("✅ Embedding model loaded.")
    return _embeddings


def get_llm_pipeline():
    """Load HuggingFace T5 model directly (no pipeline task string needed)."""
    global _llm_pipeline
    if _llm_pipeline is None:
        print(f"🔄 Loading LLM: {LLM_MODEL}")
        from transformers import T5ForConditionalGeneration, T5Tokenizer

        tokenizer = T5Tokenizer.from_pretrained(LLM_MODEL)
        model = T5ForConditionalGeneration.from_pretrained(LLM_MODEL)
        model.eval()

        def t5_generate(prompt):
            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            )
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
            )
            return tokenizer.decode(outputs[0], skip_special_tokens=True)

        _llm_pipeline = t5_generate
        print("✅ LLM loaded.")
    return _llm_pipeline

# ─────────────────────────────────────────────────────────────────────────────
# Vector Store Management
# ─────────────────────────────────────────────────────────────────────────────

def build_vectorstore(docs: List[Document]) -> FAISS:
    """Build a new FAISS vector store from a list of Document chunks."""
    global _vectorstore
    print(f"🔄 Building FAISS index from {len(docs)} chunks...")
    embeddings = get_embeddings()
    _vectorstore = FAISS.from_documents(docs, embeddings)
    save_vectorstore(_vectorstore)
    print("✅ FAISS index built and saved.")
    return _vectorstore


def save_vectorstore(vs: FAISS):
    """Persist the FAISS index to disk."""
    os.makedirs(FAISS_INDEX_DIR, exist_ok=True)
    vs.save_local(FAISS_INDEX_DIR)


def load_vectorstore() -> Optional[FAISS]:
    """Load an existing FAISS index from disk (returns None if not found)."""
    global _vectorstore
    index_file = Path(FAISS_INDEX_DIR) / "index.faiss"
    if not index_file.exists():
        return None
    print("🔄 Loading existing FAISS index...")
    embeddings = get_embeddings()
    _vectorstore = FAISS.load_local(
        FAISS_INDEX_DIR,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    print("✅ FAISS index loaded.")
    return _vectorstore


def add_documents_to_vectorstore(new_docs: List[Document]) -> FAISS:
    """Add new documents to an existing vector store (or build a new one)."""
    global _vectorstore
    embeddings = get_embeddings()

    if _vectorstore is None:
        _vectorstore = load_vectorstore()

    if _vectorstore is None:
        # No existing index — create fresh
        return build_vectorstore(new_docs)
    else:
        # Merge new docs into existing index
        print(f"🔄 Adding {len(new_docs)} new chunks to existing index...")
        new_vs = FAISS.from_documents(new_docs, embeddings)
        _vectorstore.merge_from(new_vs)
        save_vectorstore(_vectorstore)
        print("✅ Index updated and saved.")
        return _vectorstore


def get_vectorstore() -> Optional[FAISS]:
    """Return the currently loaded vector store."""
    global _vectorstore
    return _vectorstore


# ─────────────────────────────────────────────────────────────────────────────
# RAG Query Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def build_prompt(question: str, context_chunks: List[Document]) -> str:
    """
    Construct the prompt sent to the LLM.
    Uses a structured QA format compatible with flan-t5.
    """
    context_parts = []
    for i, doc in enumerate(context_chunks):
        src = doc.metadata.get("source", "unknown")
        context_parts.append(f"[Source {i+1}: {src}]\n{doc.page_content.strip()}")

    context_text = "\n\n".join(context_parts)

    prompt = (
        f"You are a helpful assistant. Answer the question below using ONLY "
        f"the provided context. If the context doesn't contain the answer, "
        f"say 'I don't have enough information in my documents to answer this.'\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )
    return prompt


def query(question: str) -> Tuple[str, List[Document]]:
    """
    Full RAG pipeline:
      1. Embed the question
      2. Retrieve top-K similar chunks from FAISS
      3. Build prompt with retrieved context
      4. Generate answer with the LLM
    
    Returns: (answer_text, retrieved_docs)
    """
    vs = get_vectorstore()
    if vs is None:
        vs = load_vectorstore()
    if vs is None:
        return (
            "⚠️ No documents indexed yet. Please upload documents first.",
            [],
        )

    # Step 1: Semantic retrieval
    retrieved_docs = vs.similarity_search(question, k=TOP_K_RESULTS)

    if not retrieved_docs:
        return ("I couldn't find relevant information in your documents.", [])

    # Step 2: Build prompt
    prompt = build_prompt(question, retrieved_docs)

    # Step 3: Generate answer
    llm = get_llm_pipeline()
    output = llm(prompt)

    # Extract generated text
    if isinstance(output, list) and len(output) > 0:
        result = output[0]
        if "generated_text" in result:
            answer = result["generated_text"]
            # For causal LMs, strip the prompt prefix
            if answer.startswith(prompt):
                answer = answer[len(prompt):].strip()
        else:
            answer = str(result)
    else:
        answer = str(output)

    return answer.strip(), retrieved_docs


def clear_index():
    """Delete the FAISS index from disk and memory."""
    global _vectorstore
    import shutil
    if Path(FAISS_INDEX_DIR).exists():
        shutil.rmtree(FAISS_INDEX_DIR)
    _vectorstore = None
    print("🗑️  FAISS index cleared.")