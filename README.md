# Sift

**Sift** - drop files in, sift answers out.

Sift is a local **RAG (Retrieval-Augmented Generation)** document assistant. You upload files, Sift indexes them, and a local **AZM GGUF model** answers questions using the most relevant parts of your documents with source/page citations.

> Local-first: no Ollama, no cloud API required for inference.

- **Repo:** https://github.com/Afnanafsal/sift
- **Model release (AZM 3B):** https://github.com/Afnanafsal/sift/releases/tag/azm-3b-v1
- **Direct model download:** https://github.com/Afnanafsal/sift/releases/download/azm-3b-v1/AZM-3B-Q4_K_M.gguf

## What Sift does

- Answers questions from your own files (RAG), not from model memory alone
- Shows grounded answers with source/page references
- Learns new files by **indexing** (fast) - no retraining needed per upload
- Runs locally with a GGUF model via `llama-cpp-python`

## Features

- **Local chat UI** (Streamlit) with chat history, upload & learn, rebuild index, clear chat, settings
- **Custom AZM model support** (GGUF, Q4_K_M)
- **Multi-format ingestion**: PDF, DOCX, PPTX, XLSX/XLS, CSV/TSV, TXT, MD, HTML/HTM, JSON/XML, RTF, code/text files, images (OCR)
- **PDF extraction + OCR fallback** (PyMuPDF + RapidOCR for scanned/image cases)
- **Hybrid retrieval**: semantic + keyword/lexical scoring, category/shelf boost, source-aware retrieval/reranking
- **Grounded answers** with source/page citations
- **REST API** (FastAPI) for programmatic Q&A
- **Evaluation scripts/test sets** for RAG + model checks

## How it works

1. **Ingest** - reads files from `docs/`, extracts text (OCR when needed), chunks content.
2. **Index** - stores chunks + metadata (source/page/category/shelf) in ChromaDB (`db/`).
3. **Retrieve** - finds relevant chunks using hybrid semantic + lexical retrieval.
4. **Answer** - sends question + retrieved context to the local AZM GGUF model.
5. **Cite** - returns an answer with source/page references.

## Tech stack

- **UI:** Streamlit
- **API:** FastAPI + Uvicorn
- **RAG/Vector DB:** ChromaDB
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`
- **LLM runtime:** `llama-cpp-python` (GGUF)
- **Extraction/OCR:** PyMuPDF, python-docx, python-pptx, openpyxl/xlrd, BeautifulSoup, RapidOCR

## Project structure

```text
Sift/
├── app.py                         # Streamlit chat UI
├── api.py                         # FastAPI endpoint (/ask)
├── ingest.py                      # Extraction, chunking, indexing
├── rag.py                         # Retrieval, prompt building, model loading
├── ask_once.py                    # Single-question answering (subprocess-safe)
├── retrieve_once.py               # Retrieval-only subprocess
├── schema_builder.py              # Per-file schema/shelf metadata builder
├── eval.py                        # Evaluation helpers
├── run_tests.py                   # Test runner
├── run_tests2.py                  # Additional test runner
├── requirements.txt               # Python dependencies
├── Dockerfile                     # Container setup
├── LICENSE                        # MIT license
├── README.md
├── .dockerignore
├── .gitattributes
├── .gitignore
├── docs/
│   ├── .gitkeep
│   └── sample-notes.txt           # Sample document
├── models/
│   ├── .gitkeep                   # Model folder (GGUF files ignored by git)
│   └── README.md                  # Model download/setup notes
├── release/
│   └── AZM-3B/
│       └── MODEL_CARD.md          # Model details / usage
├── training/
│   ├── AZM_3B_Colab_Train.ipynb   # AZM 3B training/export notebook
│   ├── azm3b_dataset.jsonl        # Training dataset
│   └── README_AZM.md              # Training notes
├── tests.csv                      # Test cases
├── tests.json                     # Test cases
└── tests2.json                    # Test cases
```

> Local-only/generated folders like `db/`, `.venv/`, `__pycache__/`, and model `.gguf` files are ignored by git.

## Quick start

### 1) Install

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
```

> Windows note: `llama-cpp-python` may need Visual C++ Build Tools if a prebuilt wheel is unavailable.

### 2) Download the AZM model

Download `AZM-3B-Q4_K_M.gguf` from:
- https://github.com/Afnanafsal/sift/releases/tag/azm-3b-v1

Place it at:

```text
models/azm-3b-q4_k_m.gguf
```

You can also use another local `.gguf` model by changing the model path in settings/env.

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

- **Documents:** PDF, DOCX, PPTX, XLSX/XLS, CSV/TSV, TXT, MD, HTML/HTM, JSON, XML, RTF
- **Images (OCR):** PNG, JPG/JPEG, WEBP, BMP, TIFF
- **Other:** best-effort text extraction for text-like files

## AZM model

AZM is a custom fine-tuned GGUF model used by Sift for local document Q&A.

- **Current release:** AZM 3B (`azm-3b-v1`)
- **Format:** GGUF (`Q4_K_M`)
- **Runtime:** `llama-cpp-python`
- **Use:** Sift RAG Q&A, LM Studio, llama.cpp

### Use in LM Studio / llama.cpp

- **LM Studio:** import the `.gguf` and chat
- **llama.cpp:**

```bash
llama-cli -m AZM-3B-Q4_K_M.gguf -p "Hello" -n 256
```

## Evaluation

Test sets and runners included:
- `tests.json`, `tests2.json`, `tests.csv`
- `run_tests.py`, `run_tests2.py`, `eval.py`

These are used to sanity-check retrieval + answer quality on known questions.

## Limitations

- Small local models can miss details or hallucinate on ambiguous cases.
- Scanned PDFs/tables/layout-heavy documents can be imperfect to extract.
- CPU inference can be slow on larger models/files.

## Roadmap

- Streaming answers + cancel/regenerate
- Better table/section chunking
- Stronger reranking
- Background indexing queue for large folders
- Hosted playground/demo

## Author

Built by **Afnan Afsal**.
