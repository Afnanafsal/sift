# AZM-3B (GGUF)

**AZM-3B** is a custom fine-tuned local GGUF model built for **Sift** (document Q&A / RAG).

## Model details

- **Name:** AZM-3B
- **Version:** `azm-3b-v1`
- **Format:** GGUF
- **Quantization:** `Q4_K_M`
- **File:** `AZM-3B-Q4_K_M.gguf`
- **Size:** ~1.93 GB
- **Intended use:** Local document question answering with retrieved context (RAG)
- **Runtime:** `llama-cpp-python`, LM Studio, llama.cpp

## Download

- Release page: https://github.com/Afnanafsal/sift/releases/tag/azm-3b-v1
- Direct download: https://github.com/Afnanafsal/sift/releases/download/azm-3b-v1/AZM-3B-Q4_K_M.gguf

## Use in Sift

1. Download `AZM-3B-Q4_K_M.gguf`
2. Place it at:

```text
Sift/models/azm-3b-q4_k_m.gguf
```

3. Install dependencies and run:

```powershell
py -m pip install -r requirements.txt
py ingest.py
py -m streamlit run app.py
```

## Use in LM Studio

- Open LM Studio
- Import/select the `AZM-3B-Q4_K_M.gguf` file
- Start chatting (best with document/context prompts)

## Use with llama.cpp

```bash
llama-cli -m AZM-3B-Q4_K_M.gguf -p "Answer using the provided context only." -n 256
```

## Recommended prompt style (for best accuracy)

Provide context and ask a direct question:

```text
Use the context to answer the question.
If the answer is not in the context, say "I don't know".

Context:
[document text]

Question:
[your question]
```

## Limitations

- Small local models can miss details or hallucinate on ambiguous prompts.
- Best results come from good retrieval/chunking and clear questions.
- Scanned/table-heavy PDFs may lose structure during extraction.
- CPU inference speed depends on your machine.

## Notes

- Runs locally (no API key).
- Designed to work with Sift's RAG pipeline for grounded answers.
