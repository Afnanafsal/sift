# Sift

**Sift** - drop files in, sift answers out.

Sift is a local **RAG (Retrieval-Augmented Generation)** document assistant. Upload your files, Sift indexes them, and a local GGUF model answers questions using the most relevant parts of your documents - with source/page references.

> Built as a local-first AI project: no Ollama, no cloud API required for inference.

## Highlights

- **Local RAG Q&A** over your own documents
- **Custom AZM GGUF model** (fine-tuned, local inference via `llama-cpp-python`)
- **Multi-format ingestion**: PDF, DOCX, PPTX, XLSX/XLS, CSV/TSV, TXT/MD/HTML/JSON/XML/RTF, code files, images (OCR)
- **PDF extraction + OCR fallback** (PyMuPDF + RapidOCR)
- **Hybrid retrieval**: semantic + keyword/lexical scoring, category/shelf boost, source-scoped retrieval
- **Grounded answers** with source/page citations
- **Chat UI** (Streamlit): chat history, upload & learn, rebuild index, clear chat, settings
- **API** (FastAPI) for programmatic use

## How it works

1. **Ingest** - reads files from `docs/`, extracts text (OCR for scanned/images), splits into chunks.
2. **Index** - stores chunks + metadata (source/page/category/shelf) in ChromaDB.
3. **Retrieve** - finds relevant chunks using hybrid semantic + lexical retrieval/reranking.
4. **Answer** - sends question + retrieved context to the local AZM GGUF model.
5. **Cite** - returns answer with source/page references.

This is **RAG, not retraining**. New files are learned by indexing (fast), not by fine-tuning the model.

## Project structure

```text
Sift/
├── app.py                  # Streamlit chat UI
├── api.py                  # FastAPI endpoint
├── ingest.py               # Extraction, chunking, indexing
├── rag.py                  # Retrieval, prompt building, model loading
├── ask_once.py             # Single-question answering (subprocess-safe)
├── retrieve_once.py        # Retrieval-only subprocess
├── schema_builder.py       # Per-file schema/shelf metadata builder
├── eval.py                 # Evaluation helpers
├── run_tests.py            # Test runner
├── requirements.txt
├── Dockerfile
├── docs/                   # Put your files here
├── db/                     # ChromaDB index (auto-created)
├── models/                 # GGUF models (local)
│   └── archive/
│       ├── AZM-1/
│       ├── AZM-1.5/
│       ├── AZM-2/
│       └── AZM-3B/
├── training/               # Training notebook + dataset
└── release/                # Model release notes/cards
```text
Sift/
├── app.py                  # Streamlit chat UI
├── api.py                  # FastAPI endpoint
├── ingest.py               # Extraction, chunking, indexing
├── rag.py                  # Retrieval, prompt building, model loading
├── ask_once.py             # Single-question answering (subprocess-safe)
├── retrieve_once.py        # Retrieval-only subprocess
├── schema_builder.py       # Per-file schema/shelf metadata builder
├── eval.py                 # Evaluation helpers
├── run_tests.py            # Test runner
├── requirements.txt
├── Dockerfile
├── docs/                   # Put your files here
├── db/                     # ChromaDB index (auto-created)
├── models/                 # GGUF models (local)
│   └── archive/
│       ├── AZM-1/
│       ├── AZM-1.5/
│       ├── AZM-2/
│       └── AZM-3B/
├── training/               # Training notebook + dataset
└── release/                # Model release notes/cards
```

## Quick start

### 1) Install

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
```

> Windows note: `llama-cpp-python` may need Visual C++ Build Tools if a prebuilt wheel is unavailable.

### 2) Add a model

Place a GGUF model in `models/` (default expected):

```text
models/azm-3b-q4_k_m.gguf
```

You can also use your own GGUF and set the model path in the app settings.

### 3) Add documents

Put files into `docs/` (or upload from the UI).

### 4) Index

```powershell
py ingest.py
```

Rebuild from scratch:

```powershell
py ingest.py --reset
```

### 5) Run the UI

```powershell
py -m streamlit run app.py
```

### 6) CLI ask

```powershell
py rag.py
```

### 7) API (optional)

```powershell
py -m uvicorn api:app --reload
```

```powershell
curl -X POST http://127.0.0.1:8000/ask ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"What does the document say about X?\"}"
```

## Supported files

- Documents: PDF, DOCX, PPTX, XLSX/XLS, CSV/TSV, TXT, MD, HTML/HTM, JSON, XML, RTF
- Images (OCR): PNG, JPG/JPEG, WEBP, BMP, TIFF
- Also attempts best-effort text extraction for other text-like files

## AZM model

AZM is a custom fine-tuned GGUF model used by Sift for local document Q&A.

- Format: GGUF (`Q4_K_M`)
- Runtime: `llama-cpp-python`
- Use cases: context-based Q&A, document assistants, local RAG

### Download / Use

- **Model release:** https://github.com/Afnanafsal/sift/releases/tag/azm-3b-v1
- **Direct download (after release asset upload):** https://github.com/Afnanafsal/sift/releases/download/azm-3b-v1/AZM-3B-Q4_K_M.gguf

Then:
- **Sift:** place as `models/azm-3b-q4_k_m.gguf`
- **LM Studio:** import the `.gguf` and chat
- **llama.cpp:** run with `llama-cli -m AZM-3B-Q4_K_M.gguf -p "Hello" -n 256`

## Evaluation

The project includes test sets (`tests.json`, `tests2.json`) and runners (`run_tests.py`, `run_tests2.py`) for manual/automated RAG+model checks.

## Limitations

- Small local models can miss details or hallucinate on messy/ambiguous cases.
- PDF table/layout extraction can be imperfect depending on the document.
- CPU inference can be slow for larger models.

## Roadmap

- Streaming answers + cancel/regenerate
- Better table/section chunking
- Cross-encoder reranker
- Background indexing queue for large folders
- Hosted playground with queue/rate limits

## Author

Built by **Afnan Afsal**.
`	ext
Sift/
├── app.py                  # Streamlit chat UI
├── api.py                  # FastAPI endpoint
├── ingest.py               # Extraction, chunking, indexing
├── rag.py                  # Retrieval, prompt building, model loading
├── ask_once.py             # Single-question answering (subprocess-safe)
├── retrieve_once.py        # Retrieval-only subprocess
├── schema_builder.py       # Per-file schema/shelf metadata builder
├── eval.py                 # Evaluation helpers
├── run_tests.py            # Test runner
├── requirements.txt
├── Dockerfile
├── docs/                   # Put your files here
├── db/                     # ChromaDB index (auto-created)
├── models/                 # GGUF models (local)
│   └── archive/
│       ├── AZM-1/
│       ├── AZM-1.5/
│       ├── AZM-2/
│       └── AZM-3B/
├── training/               # Training notebook + dataset
└── release/                # Model release notes/cards
`ama-cpp-python`)
- **Multi-format ingestion**: PDF, DOCX, PPTX, XLSX/XLS, CSV/TSV, TXT/MD/HTML/JSON/XML/RTF, code files, images (OCR)
- **PDF extraction + OCR fallback** (PyMuPDF + RapidOCR)
- **Hybrid retrieval**: semantic + keyword/lexical scoring, category/shelf boost, source-scoped retrieval
- **Grounded answers** with source/page citations
- **Chat UI** (Streamlit): chat history, upload & learn, rebuild index, clear chat, settings
- **API** (FastAPI) for programmatic use

## How it works

1. **Ingest** - reads files from `docs/`, extracts text (OCR for scanned/images), splits into chunks.
2. **Index** - stores chunks + metadata (source/page/category/shelf) in ChromaDB.
3. **Retrieve** - finds relevant chunks using hybrid semantic + lexical retrieval/reranking.
4. **Answer** - sends question + retrieved context to the local AZM GGUF model.
5. **Cite** - returns answer with source/page references.

This is **RAG, not retraining**. New files are learned by indexing (fast), not by fine-tuning the model.

text
Sift/
├── app.py                  # Streamlit chat UI
├── api.py                  # FastAPI endpoint
├── ingest.py               # Extraction, chunking, indexing
├── rag.py                  # Retrieval, prompt building, model loading
├── ask_once.py             # Single-question answering (subprocess-safe)
├── retrieve_once.py        # Retrieval-only subprocess
├── schema_builder.py       # Per-file schema/shelf metadata builder
├── eval.py                 # Evaluation helpers
├── run_tests.py            # Test runner
├── requirements.txt
├── Dockerfile
├── docs/                   # Put your files here
├── db/                     # ChromaDB index (auto-created)
├── models/                 # GGUF models (local)
│   └── archive/
│       ├── AZM-1/
│       ├── AZM-1.5/
│       ├── AZM-2/
│       └── AZM-3B/
├── training/               # Training notebook + dataset
└── release/                # Model release notes/cards
```

## Quick start

### 1) Install

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
```

> Windows note: `llama-cpp-python` may need Visual C++ Build Tools if a prebuilt wheel is unavailable.

### 2) Add a model

Place a GGUF model in `models/` (default expected):

```text
models/azm-3b-q4_k_m.gguf
```

You can also use your own GGUF and set the model path in the app settings.

### 3) Add documents

Put files into `docs/` (or upload from the UI).

### 4) Index

```powershell
py ingest.py
```

Rebuild from scratch:

```powershell
py ingest.py --reset
```

### 5) Run the UI

```powershell
py -m streamlit run app.py
```

### 6) CLI ask

```powershell
py rag.py
```

### 7) API (optional)

```powershell
py -m uvicorn api:app --reload
```

```powershell
curl -X POST http://127.0.0.1:8000/ask ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"What does the document say about X?\"}"
```

## Supported files

- Documents: PDF, DOCX, PPTX, XLSX/XLS, CSV/TSV, TXT, MD, HTML/HTM, JSON, XML, RTF
- Images (OCR): PNG, JPG/JPEG, WEBP, BMP, TIFF
- Also attempts best-effort text extraction for other text-like files

## AZM model

AZM is a custom fine-tuned GGUF model used by Sift for local document Q&A.

- Format: GGUF (`Q4_K_M`)
- Runtime: `llama-cpp-python`
- Use cases: context-based Q&A, document assistants, local RAG

### Download / Use

- **Model release:** https://github.com/Afnanafsal/sift/releases/tag/azm-3b-v1
- **Direct download (after release asset upload):** https://github.com/Afnanafsal/sift/releases/download/azm-3b-v1/AZM-3B-Q4_K_M.gguf

Then:
- **Sift:** place as `models/azm-3b-q4_k_m.gguf`
- **LM Studio:** import the `.gguf` and chat
- **llama.cpp:** run with `llama-cli -m AZM-3B-Q4_K_M.gguf -p "Hello" -n 256`

## Evaluation

The project includes test sets (`tests.json`, `tests2.json`) and runners (`run_tests.py`, `run_tests2.py`) for manual/automated RAG+model checks.

## Limitations

- Small local models can miss details or hallucinate on messy/ambiguous cases.
- PDF table/layout extraction can be imperfect depending on the document.
- CPU inference can be slow for larger models.

## Roadmap

- Streaming answers + cancel/regenerate
- Better table/section chunking
- Cross-encoder reranker
- Background indexing queue for large folders
- Hosted playground with queue/rate limits

## Author

Built by **Afnan Afsal**.

