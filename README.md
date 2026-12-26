# Sift

**Sift** — drop files in, sift answers out.

Sift is a local RAG (Retrieval-Augmented Generation) project: you put your files in a folder, Sift indexes them, and your own GGUF model answers questions using the most relevant parts of those files. After the first model/download setup, it can run offline.

## What Sift does

- Reads your files from `docs/` (PDF, DOCX, TXT, MD)
- Splits them into small overlapping chunks
- Turns chunks into embeddings and stores them in ChromaDB
- Finds the most relevant chunks for a question
- Sends those chunks + your question to your local GGUF model
- Returns an answer with source file and page number

This is **RAG**, not model training. Your files are looked up at question time, so adding new files does **not** require retraining the model.

## Project structure

```text
Sift/
├── docs/            # Put your files here
├── db/              # ChromaDB index (created automatically)
├── models/          # Put your GGUF model here (e.g. myai.gguf)
├── ingest.py        # Reads files, chunks, stores embeddings
├── rag.py           # Retrieves chunks and answers questions (CLI)
├── app.py           # Streamlit web UI
├── api.py           # FastAPI endpoint
├── tests.csv        # Manual test questions
├── requirements.txt
├── Dockerfile
└── README.md
```

## Quick start

### 1. Install dependencies

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
```

> Windows note: `llama-cpp-python` may need Visual C++ build tools if a prebuilt wheel is not available for your Python version. If install fails, use a supported Python version or follow the official llama-cpp-python wheel instructions.

### 2. Add a model

Place a GGUF model in `models/`.

- For first tests, download a small instruction-tuned GGUF (for example `Qwen2.5-0.5B-Instruct` or `Qwen2.5-1.5B-Instruct` GGUF) and name it:

```text
models/myai.gguf
```

- Later, replace it with your own fine-tuned model exported as GGUF.

> Note: small models can make mistakes. A 1.5B model is usually better than 0.5B if your machine can run it.

### 3. Add your files

Copy files into `docs/`.

Example:

```text
docs/
  notes.pdf
  syllabus.docx
  project.md
```

### 4. Index the files

```powershell
py ingest.py
```

Rebuild the index from scratch (use this after editing/deleting files):

```powershell
py ingest.py --reset
```

### 5. Ask questions (CLI)

```powershell
py rag.py
```

Options:

```powershell
py rag.py --model models/myai.gguf --n-results 4 --ctx 4096
```

### 6. Run the web app

```powershell
py -m streamlit run app.py
```

The web UI supports upload, indexing, chat, and source display.

### 7. Run the API (optional)

```powershell
py -m uvicorn api:app --reload
```

Example request:

```powershell
curl -X POST http://127.0.0.1:8000/ask ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"What does the document say about X?\"}"
```

## How the RAG pipeline works

```text
ADDING FILES (once per file)
docs/ -> read text -> split into chunks -> embeddings -> ChromaDB (db/)

ASKING (every question)
question -> embed/search ChromaDB -> top chunks -> prompt + your model -> answer + sources
```

### Pipeline details

| Stage | What happens | In Sift |
|---|---|---|
| Read | Extract text from PDF/DOCX/TXT/MD | `ingest.py` (`pypdf`, `python-docx`) |
| Chunk | Split text into overlapping pieces so retrieval is precise | `chunk_text()` (800 chars, 120 overlap) |
| Embed | Convert chunks into vectors that capture meaning | ChromaDB embedding function |
| Store | Save vectors + text + metadata (source, page) | `db/` Chroma persistent collection |
| Retrieve | Find the closest chunks for the question | `rag.py` / `retrieve()` |
| Answer | Model answers using only retrieved notes | `rag.py` / `answer_question()` |
| Show sources | Display file + page used for the answer | CLI + Streamlit UI |

## Your own model plan (no Ollama needed at runtime)

The goal: **use Ollama only to help generate training data, then train/export your own model and run it offline with your own app**.

### 1. Make training data

- Pick a topic/domain.
- Use a local model in Ollama (example: `qwen2.5:7b`) to generate 500–2000 question/answer pairs.
- Manually review and remove wrong/weak answers.

### 2. Fine-tune a small base model

- Base model example: `Qwen2.5-0.5B-Instruct` (small, practical for learning).
- Fine-tune with Unsloth on Google Colab (free GPU is enough for small models).
- Save the fine-tuned result.

### 3. Export to GGUF

- Export/convert the fine-tuned model to `myai.gguf`.
- Put it in `models/myai.gguf`.

### 4. Run offline with your own runner

Sift uses `llama-cpp-python` (llama.cpp engine) to run the GGUF locally:

```python
from llama_cpp import Llama
llm = Llama(model_path="models/myai.gguf", n_ctx=2048)
```

After this, Ollama is not required to run Sift.

### How to describe it honestly (portfolio)

Use wording like:

> "I built Sift, a local RAG app. I fine-tuned a small Qwen model on my dataset and exported it to GGUF, then ran it offline with a custom Python runner (llama.cpp). The app uses ChromaDB for document retrieval and shows source citations."

Also be clear about what you did:
- **Fine-tuned model:** your trained/adapted model
- **From-scratch model (optional separate experiment):** tiny model trained for learning (e.g., nanoGPT-style)

## Testing and quality checks

Use `tests.csv` to track quality.

Recommended test process:
1. Pick 20–30 real questions from your files.
2. Write the expected answer and expected source.
3. Run each question in Sift.
4. Score: correct / partial / wrong / "I don't know".
5. Re-test after every change (chunk size, n_results, prompt, model).

Good demo proof:

> "Improved answer accuracy from X% to Y% after tuning chunk size and retrieval."

## Known limitations (current starter)

- Scanned PDFs/images need OCR before they can be indexed.
- Retrieval returns top chunks (good for specific questions), not full-document summaries across all 100 files.
- Default Chroma embedding model is downloaded on first run (internet needed once).
- Small GGUF models may answer poorly or miss context.
- If files are edited/deleted, run `py ingest.py --reset` to rebuild the index.

## Next improvements (best order)

1. **Better PDF extraction with page-aware cleanup** (already partly done) and OCR support.
2. **Hybrid search** (keyword + vector) for names/codes.
3. **Reranker** (retrieve 20, rerank to top 4).
4. **Chat memory** with context limits.
5. **Evaluation script** to score `tests.csv` automatically.
6. **Multilingual support** (Malayalam) with multilingual embeddings + suitable model.
7. **Auth/logging/rate limits** in FastAPI for deployment.

## Troubleshooting

- **`Model not found`**: check `models/myai.gguf` path.
- **`Index not found`**: run `py ingest.py`.
- **No readable text in PDF**: the PDF may be scanned; use OCR.
- **Bad answers**: try a larger model (1.5B+), increase `n_results`, or rebuild index with better source files.
- **Slow on CPU**: use a smaller model, reduce context size, or reduce max tokens.

## License

Add a license if you plan to publish this project.
