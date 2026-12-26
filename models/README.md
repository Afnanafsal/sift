# Models

Place local GGUF models in this folder.

## Recommended (current)

- **AZM 3B**: `azm-3b-q4_k_m.gguf`

Download from:
https://github.com/Afnanafsal/sift/releases/tag/azm-3b-v1

Direct download:
https://github.com/Afnanafsal/sift/releases/download/azm-3b-v1/AZM-3B-Q4_K_M.gguf

## After download

Your path should look like:

```text
Sift/models/azm-3b-q4_k_m.gguf
```

Then run:

```powershell
py ingest.py
py -m streamlit run app.py
```

## Notes

- `.gguf` model files are intentionally ignored by git (large files).
- You can keep multiple versions in `models/archive/`.
