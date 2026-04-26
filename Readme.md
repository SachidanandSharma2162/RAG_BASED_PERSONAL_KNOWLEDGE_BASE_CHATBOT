# 📚 RAG Personal Knowledge Base Chatbot

Ask questions from your own PDFs, notes, and emails — fully local, no OpenAI key needed.

## Tech Stack

| Layer | Tool |
|---|---|
| UI | Streamlit |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (HuggingFace) |
| Vector Store | FAISS (Facebook AI Similarity Search) |
| LLM | `google/flan-t5-base` (HuggingFace, local) |
| Document Parsing | PyMuPDF, Python stdlib |
| Orchestration | LangChain |

---

## 📁 File Structure

```
rag-knowledge-base/
├── app.py                  ← Streamlit UI
├── rag_engine.py           ← FAISS + HuggingFace RAG pipeline
├── document_processor.py   ← PDF/TXT/MD/email/CSV loader & chunker
├── config.py               ← All settings in one place
├── requirements.txt        ← Python dependencies
├── .env.example            ← Environment variables template
└── README.md
```

---

## ⚙️ Setup

### 1. Clone / create the folder

```bash
mkdir rag-knowledge-base && cd rag-knowledge-base
# (copy all files here)
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU users:** Replace `faiss-cpu` with `faiss-gpu` and install the CUDA-compatible torch.

### 4. (Optional) Set up environment variables

```bash
cp .env.example .env
# Edit .env if you need a HuggingFace token for gated models
```

### 5. Run the app

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🚀 Usage

1. **Upload documents** — Use the sidebar to upload PDFs, `.txt`, `.md`, `.eml`, or `.csv` files
2. **Click "Index Documents"** — Chunks are embedded and stored in FAISS
3. **Ask questions** — Type in the chat box and hit "Ask →"
4. **See sources** — Expand "Retrieved Context" to see which chunks were used

---

## 🔧 Configuration (`config.py`)

| Setting | Default | Description |
|---|---|---|
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | HuggingFace sentence-transformer |
| `LLM_MODEL` | `flan-t5-base` | Local LLM for answer generation |
| `CHUNK_SIZE` | `500` | Characters per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between chunks |
| `TOP_K_RESULTS` | `4` | Chunks retrieved per query |
| `MAX_NEW_TOKENS` | `512` | Max answer length |

### Upgrading the LLM

For better quality, change `LLM_MODEL` in `config.py`:

```python
# Better quality (needs ~3GB RAM)
LLM_MODEL = "google/flan-t5-large"

# Best quality (needs GPU + ~14GB VRAM)
LLM_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
```

---

## 📄 Supported File Types

| Extension | Description |
|---|---|
| `.pdf` | PDF documents (research papers, books, reports) |
| `.txt` | Plain text notes |
| `.md` | Markdown notes |
| `.eml` | Email files |
| `.csv` | Spreadsheet/tabular data |

---

## 🧠 How RAG Works

```
User Question
      │
      ▼
[Embedding Model] → question vector
      │
      ▼
[FAISS Index] → Top-K similar document chunks
      │
      ▼
[Prompt Builder] → "Context: ... Question: ..."
      │
      ▼
[flan-t5 LLM] → Answer
```

---

## 🛠️ Troubleshooting

**`torch` not found:**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**`fitz` not found (PDF parsing):**
```bash
pip install pymupdf
```

**Model download slow:**
Models are cached in `~/.cache/huggingface` after first download.

**Out of memory:**
Switch to `flan-t5-small` or reduce `CHUNK_SIZE` and `MAX_NEW_TOKENS` in `config.py`.