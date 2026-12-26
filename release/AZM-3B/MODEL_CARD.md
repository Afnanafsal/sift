# AZM-3B (GGUF)

Custom fine-tuned local model for Sift (document Q&A / RAG).

## File
- AZM-3B-Q4_K_M.gguf (Q4_K_M quantized GGUF)

## Use in Sift
1. Put the .gguf in Sift/models/azm-3b-q4_k_m.gguf
2. Run Sift (python -m streamlit run app.py)

## Use in LM Studio
- Import the .gguf model file and start chat.

## Use with llama.cpp
`ash
llama-cli -m AZM-3B-Q4_K_M.gguf -p "Hello" -n 256
`

## Notes
- Runs locally (no API key)
- Best with document/context prompts (RAG)
- ~4-8GB RAM recommended
