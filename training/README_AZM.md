# AZM 1.0.0 (your own model)

Goal: make **AZM 1.0.0** — your own branded AI model based on a small Qwen model, fine-tuned on your data, exported to GGUF, and used by Sift offline (no Ollama runtime).

## What “your own model” means (honest)

- **Not this:** copying Qwen and claiming you trained it from scratch.
- **Yes this:** take a small Qwen base/instruct model, fine-tune it on your own dataset, export it as GGUF, name it **AZM 1.0.0**, and run it in your own app.

For portfolio/interviews say:
> “AZM 1.0.0 is a fine-tuned Qwen-based model (LoRA fine-tune) exported to GGUF and served locally in my Sift RAG app.”

## AZM 1.0.0 build plan

### 1) Pick base model
Use a small base (good for learning + local run):
- `Qwen/Qwen2.5-0.5B-Instruct` (small)
- `Qwen/Qwen2.5-1.5B-Instruct` (better quality, needs more RAM)

### 2) Create your dataset
Make 500–2000+ high-quality examples in JSONL (`training/azm_dataset.jsonl`).

Format (chat-style):
```json
{"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}
```

Tips:
- Use your own domain (college notes, your projects, FAQs, Malayalam/English mix if needed).
- Keep answers correct and consistent.
- Include “I don't know” examples when context is missing (helps RAG behavior).

You can generate draft Q&A with Ollama/Qwen once, then **manually clean** it.

### 3) Fine-tune on Google Colab (free GPU)
Use Unsloth for LoRA fine-tuning.

Install:
```bash
pip install unsloth transformers datasets trl accelerate
```

Training concept (simplified):
- load base Qwen model
- load `azm_dataset.jsonl`
- fine-tune with LoRA
- save LoRA adapter and merged model

Output name:
- `AZM-1.0.0`

### 4) Export to GGUF
Export the fine-tuned model to GGUF (llama.cpp format), e.g.:
- `azm-1.0.0-q4_k_m.gguf`

Then place it here:
```text
D:\Sift\models\myai.gguf
```
(or update Sift setting to point to the AZM GGUF file)

### 5) Run in Sift (no Ollama)
Sift already runs local GGUF via `llama-cpp-python`.

Once `models/myai.gguf` is your AZM GGUF:
- open Sift
- ask questions
- answers come from **AZM 1.0.0 + your docs (RAG)**

## Recommended dataset for AZM 1.0.0

Make the dataset match your product:
- document Q&A examples
- “answer only from context” examples
- short factual answers
- source-aware answers
- refusal/unknown examples

Example:
```json
{"messages":[{"role":"user","content":"Context: Adil's final grade is 67.56%. Question: What was Adil's final grade?"},{"role":"assistant","content":"67.56%"}]}
```

## Result

When done, you’ll have:
- **AZM 1.0.0** (your fine-tuned GGUF model)
- **Sift** (your local RAG app)
- No Ollama required at runtime
