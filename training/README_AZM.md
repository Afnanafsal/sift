# AZM Training Notes

This folder contains training/export artifacts for the **AZM** model line used by Sift.

## Current included files

- `AZM_3B_Colab_Train.ipynb` - Colab notebook for training/export workflow
- `azm3b_dataset.jsonl` - main training dataset (JSONL)
- `azm3b_v2_fixes.jsonl` - targeted fix examples from real failed/weak Q&A cases (for next AZM version)
- `azm_chat_rag_dataset.jsonl` - conversational + RAG dataset (human-like chat + grounded answers)
- `azm_next_chat_rag_merged.jsonl` - merged next-version training candidate (main + chat/RAG + fixes)
- `README_AZM.md` - this file

## Goal

Build and export an **AZM** GGUF model for local use in Sift (RAG document Q&A), with no runtime dependency on cloud APIs.

## Dataset format (chat-style JSONL)

```json
{"messages":[{"role":"user","content":"Context: ... Question: ..."},{"role":"assistant","content":"..."}]}
```

## Recommended data quality rules

- Keep answers factual and grounded in the provided context.
- Include "I don't know" examples when context is missing.
- Include document Q&A, summary, and extraction-style examples.
- Keep formatting consistent (short, direct answers).

## Output naming

Use AZM-branded names for exports, for example:
- `AZM-3B-Q4_K_M.gguf`

## Local use (Sift)

Place the exported GGUF in:

```text
Sift/models/azm-3b-q4_k_m.gguf
```

Then run:

```powershell
py ingest.py
py -m streamlit run app.py
```

## Notes

- RAG quality depends on both retrieval/chunking and model quality.
- For better accuracy, improve dataset coverage and keep answers grounded to context.
